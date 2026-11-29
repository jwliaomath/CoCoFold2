"""Small CPU checks for the two single-GPU ablation entry points."""

import pytest
import torch

from ablation import _train as ablation
from randomness import seed_legacy
from structure_io import read_template
from test_b2_inputs import train_fixture
from test_foundations import fake_protenix


def test_ablation_requires_repeated_microbatch_decoding(tmp_path):
    args, _ = train_fixture(tmp_path)
    args.decode_mode = 'auto'
    assert ablation.configure_mode(args, 'finetune').decode_mode == 'legacy'
    args.decode_mode = 'shared'
    with pytest.raises(ValueError, match='decode and align every microbatch'):
        ablation.configure_mode(args, 'finetune')


def test_random_uses_advancing_samples_and_finetune_uses_fixed_noise(tmp_path, monkeypatch):
    """The ablation wrapper must preserve the sampler's stochasticity mode."""
    args, cache = train_fixture(tmp_path)
    cache.update(z_bias=None, z_mul=None)
    cache['configs'].diffusion_seed = 17
    cache['configs'].rng_mode = 'legacy'
    base = read_template(args.cif_path)[0].unsqueeze(0)
    patterns = torch.arange(base.numel(), dtype=base.dtype).reshape_as(base) / base.numel()

    def sampler(*, configs, pair_z, **_):
        if configs.train_deterministic:
            torch.manual_seed(configs.diffusion_seed)
        return base + patterns * pair_z.mean() + .03 * torch.randn_like(base)

    monkeypatch.setattr(ablation, '_sample_diffusion', sampler)
    module = torch.nn.Identity()

    ablation.configure_mode(args, 'random')
    cache['configs'].train_deterministic = args.train_deterministic
    seed_legacy(17)
    first, second = ablation.sample(cache, module), ablation.sample(cache, module)
    assert not torch.equal(first, second)
    seed_legacy(17)
    torch.testing.assert_close(first, ablation.sample(cache, module), rtol=0, atol=0)

    ablation.configure_mode(args, 'finetune')
    cache['configs'].train_deterministic = args.train_deterministic
    torch.testing.assert_close(ablation.sample(cache, module), ablation.sample(cache, module),
                               rtol=0, atol=0)


def test_each_structure_is_refitted_and_keeps_coordinate_gradient():
    reference = torch.tensor([[0., 0., 0.], [2., 0., 0.], [0., 3., 0.],
                              [0., 0., 4.], [1., 2., 3.]])
    rotations = (torch.eye(3), torch.tensor([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]]))
    for rotation in rotations:
        raw = (reference @ rotation.T + torch.tensor([10., -8., 6.])).requires_grad_()
        aligned, fitted_rotation, fitted_translation = ablation.align_to_reference(raw, reference)
        torch.testing.assert_close(aligned, reference, rtol=0, atol=1e-5)
        assert not fitted_rotation.requires_grad and not fitted_translation.requires_grad
        aligned.square().sum().backward()
        assert raw.grad is not None and torch.isfinite(raw.grad).all()
        assert raw.grad.abs().sum() > 0


@pytest.mark.parametrize('mode', ['random', 'finetune'])
def test_one_epoch_checkpoint_matches_exported_structure(tmp_path, monkeypatch, fake_protenix, mode):
    args, cache = train_fixture(tmp_path)
    cache.update(z_bias=None, z_mul=None)
    torch.save(cache, args.diffusion_data_dir)
    args.epochs = 1
    args.lr_diffusion = 1e-4
    args.projection_frame = 'fixed'
    args.projection_origin = (2., 2., 2.)
    base = read_template(args.cif_path)[0].unsqueeze(0)
    pattern = torch.arange(base.numel(), dtype=base.dtype).reshape_as(base) / base.numel()

    def sampler(*, configs, denoise_net, pair_z, z_trunk, **_):
        if configs.train_deterministic:
            torch.manual_seed(configs.diffusion_seed)
        latent = pair_z if z_trunk is None else z_trunk
        return base + .05 * torch.randn_like(base) + pattern * latent.mean() * denoise_net.scale

    monkeypatch.setattr(ablation, '_sample_diffusion', sampler)
    ablation.run(args, mode)
    saved = torch.load(tmp_path/'run_1.pth', map_location='cpu', weights_only=False)
    structure = read_template(tmp_path/'run_1.cif')[0]
    expected = saved['pred_dict']['coordinate'][0] @ saved['rotation'].T + saved['translation']
    torch.testing.assert_close(structure, expected, rtol=0, atol=1e-6)
    assert saved['ablation_mode'] == mode
    assert saved['projection_frame'] == 'fixed'
    assert saved['export_sampling']['fixed_noise'] is (mode == 'finetune')
    assert saved['training_progress']['coordinate_step'] == saved['training_progress']['global_step']
    assert saved['training_progress']['epoch_completed'] == 1
    assert 'training_resume' not in saved
    if mode == 'random':
        assert saved['z_bias'] is not None and torch.isfinite(saved['z_bias']).all()
        assert torch.equal(saved['model_state']['scale'], cache['model_state']['scale'])
    else:
        assert saved['z_bias'] is None
        assert torch.isfinite(saved['model_state']['scale'])
