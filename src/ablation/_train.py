"""Shared runner for the historical Random and Fine-tuning ablations.

Random optimizes a latent bias while resampling diffusion stochasticity.
Fine-tuning optimizes diffusion weights with fixed stochasticity. Both refit
the rigid transform to the supplied reference CIF for *every* sample, as the
original experiments did. The transform is detached, but coordinates retain
their gradient through the projection and FRC loss.
"""

import json
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from checkpoint_io import atomic_save_checkpoint
from checkpoint_sampling import preserve_sampling, sampling_snapshot
from cli_utils import positive_float
from ctf import compute_ctf
from gmm import gmm_from_arguments
from input_validation import move_tree, validate_train_inputs
from randomness import apply_seed_settings, data_loader_options, resolve_seeds, seed_legacy
from run_recording import current_record, recorded
from train import _sample_diffusion, build_parser as build_train_parser
from training_output import export_training_structure
from utils import cif_to_tensor, compute_frc, kabsch_alignment


def build_parser():
    parser = build_train_parser()
    parser.description = "Single-GPU CoCoFold2 Random or Fine-tuning ablation."
    parser.epilog = ("Both ablations decode and align every microbatch. "
                     "Decode modes auto and legacy both resolve to legacy in this runner.")
    parser.set_defaults(decode_mode='legacy')
    parser.add_argument('--lr-diffusion', type=positive_float, default=1e-4,
                        help='AdamW learning rate for diffusion weights in Fine-tuning (default: %(default)s).')
    return parser


def configure_mode(args, mode):
    """Apply ablation semantics before seed resolution or input validation."""
    if mode not in ('random', 'finetune'):
        raise ValueError(f'Unknown ablation: {mode}')
    args.train_deterministic = mode == 'finetune'
    if args.resume or args.warm_start or args.max_steps is not None:
        raise ValueError('These ablations require a fresh complete run; resume/warm-start/max-steps are unsupported')
    if args.coordinate_mode != 'global' or args.block_alignment:
        raise ValueError('These ablations use a single global CIF alignment; block mode is unsupported')
    if args.halfmap1 or args.halfmap2:
        raise ValueError('Half-map weights are not supported by the active ablation FRC loss')
    if not args.learn_gmm:
        raise ValueError('The original Random and Fine-tuning ablations both learn GMM amplitudes and widths')
    if getattr(args, 'decode_mode', 'legacy') == 'shared':
        raise ValueError('These ablations decode and align every microbatch; use --decode-mode legacy')
    args.decode_mode = 'legacy'
    return args


def align_to_reference(raw, reference):
    """Refit each stochastic structure, without differentiating through SVD."""
    with torch.no_grad():
        _, rotation, translation = kabsch_alignment(raw, reference, return_transform=True)
    return raw @ rotation.T + translation, rotation, translation


def sample(cache, module, bias=None):
    z, pair = cache['z_trunk'], cache['pair_z']
    return _sample_diffusion(
        configs=cache['configs'], training=False, denoise_net=module,
        input_feature_dict=cache['input_feature_dict'],
        s_inputs=cache['s_inputs'], s_trunk=cache['s_trunk'],
        z_trunk=z + bias if z is not None and bias is not None else z,
        pair_z=pair + bias if z is None and bias is not None else pair,
        p_lm=cache['p_lm'], c_l=cache['c_l'], N_sample=cache['N_sample'],
        noise_schedule=cache['noise_schedule'], inplace_safe=False,
        enable_efficient_fusion=cache['enable_efficient_fusion'],
    )


def ctf_for_batch(parameters, frequencies, box_size, device):
    voltage, defocus_u, defocus_v, astigmatism, cs, amplitude, phase_shift, _ = parameters.float().T
    ctf = compute_ctf(
        freqs=frequencies, dfu=defocus_u[:, None], dfv=defocus_v[:, None],
        dfang=astigmatism[:, None], volt=voltage[:, None], cs=cs[:, None],
        w=amplitude[:, None], phase_shift=phase_shift[:, None], bfactor=None,
    )
    return ctf.reshape(len(parameters), 1, box_size, box_size).to(device=device, dtype=torch.float32)


def run(args, mode):
    configure_mode(args, mode)
    return _run_recorded(args, mode)


@recorded('train')
def _run_recorded(args, mode):
    settings = resolve_seeds(args)
    cache, dataset, report = validate_train_inputs(args)
    record = current_record()
    record.resolved('preflight', report, 'Validated STAR, CIF, cache and projection configuration')
    record.resolved('ablation', dict(mode=mode, fixed_noise=args.train_deterministic,
                    seed_settings=settings, alignment='Kabsch per sample to reference CIF',
                    decode_mode=args.decode_mode,
                    optimizer_target='latent_bias' if mode == 'random' else 'diffusion_weights',
                    loss='legacy minibatch-summed FRC plus GMM regularization',
                    gmm_learning=True, halfmap_weights_used_in_loss=False),
                    'Historical ablation behavior with current renderer and sampler')
    if args.check_inputs:
        print(json.dumps(report, indent=2))
        return report

    if cache.get('coordinate_transform') is not None:
        raise ValueError('A component-alignment checkpoint cannot initialize these global ablations')
    from checkpoint_sampling import is_refinement
    if is_refinement(cache):
        raise ValueError('Use an initial prediction cache, not a refinement checkpoint')
    from protenix.model.modules.diffusion import DiffusionModule

    device = torch.device(args.device)
    cache = move_tree(cache, device)
    configs = cache['configs']
    configs.train_deterministic = args.train_deterministic
    apply_seed_settings(configs, settings)
    module = DiffusionModule(**configs.model.diffusion_module).to(device)
    module.load_state_dict(cache['model_state'])
    module.eval()  # The original scripts keep eval mode even when weights are trainable.
    module.requires_grad_(mode == 'finetune')

    # Seed once per run, never once per sample. In Random mode the sampler's
    # train_deterministic=False branch consumes an advancing RNG on every call.
    seed_legacy(settings['seed'])
    with torch.no_grad():
        first = sample(cache, module)[0]
        second = sample(cache, module)[0]
    record.event('initial_samples', raw_coordinate_mse=float(torch.mean((first-second)**2)))

    reference, atom_weights = cif_to_tensor(args.cif_path)
    reference = reference.to(device)
    gmm = gmm_from_arguments(atom_weights, args, shape_device=device)
    gmm.set_learning_enabled(True)
    bias = None
    if mode == 'random':
        target = cache['z_trunk'] if cache['z_trunk'] is not None else cache['pair_z']
        bias = torch.zeros_like(target, requires_grad=True)
        optimizer = torch.optim.AdamW([bias], lr=args.lr_bias)
    else:
        optimizer = torch.optim.AdamW(module.parameters(), lr=args.lr_diffusion)
    optimizer.add_param_group({'params': gmm.amplitude_parameters(), 'lr': args.lr_atom_weights})
    optimizer.add_param_group({'params': gmm.shape_parameters(), 'lr': args.lr_sdevs})

    prefix = str(args.output_trained_model_dir)
    aligned_initial, _, _ = align_to_reference(second, reference)
    for output in export_training_structure(args.cif_path, prefix+'_',
                                            second.detach().cpu().numpy(), args.output_format):
        record.artifact(output, 'initial_structure_raw')
    for output in export_training_structure(args.cif_path, prefix+'aligned_initial',
                                            aligned_initial.detach().cpu().numpy(), args.output_format):
        record.artifact(output, 'initial_structure_aligned')

    box = int(args.boxsize)
    apix = float(args.apix)
    axes = np.linspace(-0.5, 0.5, box, endpoint=False)
    frequencies = np.stack(np.meshgrid(axes, axes), -1).reshape(-1, 2) / apix
    frequencies = torch.from_numpy(frequencies).unsqueeze(0).float()
    center = torch.tensor(args.density_center if args.density_center is not None
                          else [box/2, box/2], device=device, dtype=torch.float32)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                            **data_loader_options(settings))
    global_step = 0
    for epoch in range(args.epochs):
        for batch_number, batch in enumerate(dataloader):
            started = time.monotonic()
            images, parameters, translations, rotations, _, _ = batch
            images = images[:, None].to(device=device, dtype=torch.float32)
            translations = translations.to(device=device, dtype=torch.float32)
            rotations = rotations.to(device=device, dtype=torch.float32)
            ctf = ctf_for_batch(parameters, frequencies, box, device)
            frc_total = 0.0
            penalty_total = 0.0
            optimizer.zero_grad()
            for start in range(0, len(images), args.mini_batch_size):
                stop = min(start+args.mini_batch_size, len(images))
                raw = sample(cache, module, bias)[0]
                aligned, _, _ = align_to_reference(raw, reference)
                projected = gmm(
                    atoms_coord=aligned.reshape(1, -1, 3),
                    resolution=float(args.resolution), rotation=rotations[start:stop],
                    trans=translations[start:stop], density_center=center,
                    box_size=box, cutoff_range=5,
                    sigma_factor=1/(np.pi*np.sqrt(2)), apix=apix,
                    projection_frame=args.projection_frame,
                    projection_origin=args.projection_origin,
                ) * float(args.particle_sign)
                frc = -compute_frc(proj=projected.float(), data=images[start:stop],
                                   ctf=ctf[start:stop], box_size=box,
                                   max_freq=2*apix/float(args.map_resolution)) / len(images)
                penalty = gmm.regularization((0.1, 0.8, 1.0, 20.0))
                (frc + penalty).backward()
                frc_total += float(frc.detach())
                penalty_total += float(penalty.detach())
            optimizer.step()
            global_step += 1
            elapsed = time.monotonic()-started
            memory = (int(torch.cuda.max_memory_allocated(device)) if device.type == 'cuda' else None)
            record.event('train_step', epoch=epoch, batch=batch_number, global_step=global_step,
                         frc_loss=frc_total, penalty=penalty_total,
                         total_loss=frc_total+penalty_total, n_particles=len(images),
                         elapsed_seconds=elapsed, peak_memory_bytes=memory)
            print(f'{mode} epoch={epoch+1} batch={batch_number+1}/{len(dataloader)} '
                  f'frc={frc_total:.6g} penalty={penalty_total:.6g} time={elapsed:.2f}s', flush=True)

        # Export a fresh post-update sample and its own fitted transform. Preserve
        # the training stream so Random's next epoch continues resampling.
        snapshot = sampling_snapshot(configs, device)
        with torch.no_grad(), preserve_sampling(configs):
            exported = sample(cache, module, bias)
            aligned, rotation, translation = align_to_reference(exported[0], reference)
        pred_dict = dict(cache['pred_dict'], coordinate=exported)
        checkpoint = dict(cache)
        checkpoint.update(
            checkpoint_schema={'name': 'cocofold2_refinement', 'version': 1},
            ablation_mode=mode, refinement_sampler='global',
            refinement_seed_settings=dict(settings), export_sampling=snapshot,
            training_progress={'epoch_completed': epoch+1, 'global_step': global_step,
                               'coordinate_step': global_step},
            model_state=module.state_dict(), opt_state=optimizer.state_dict(),
            pred_dict=pred_dict, z_bias=bias, z_mul=None,
            atom_weights=gmm.atom_weights, sdevs=gmm.sdevs if gmm.kernel == 'legacy' else None,
            gmm=gmm.export_checkpoint(), gmm_kernel=gmm.kernel,
            gmm_learning_enabled=True, structure_output_format=args.output_format,
            projection_frame=args.projection_frame,
            projection_origin=tuple(args.projection_origin),
            rotation=rotation, translation=translation,
        )
        path = prefix+str(epoch+1)+'.pth'
        atomic_save_checkpoint(checkpoint, path)
        record.artifact(path, 'checkpoint')
        record.event('checkpoint_saved', path=path, epoch_completed=epoch+1,
                     global_step=global_step, resume_supported=False,
                     export_fixed_noise=snapshot['fixed_noise'])
        for output in export_training_structure(args.cif_path, prefix+str(epoch+1),
                                                aligned.detach().cpu().numpy(), args.output_format):
            record.artifact(output, 'structure')
        record.event('epoch_end', epoch=epoch+1, global_step=global_step)
        if device.type == 'cuda':
            torch.cuda.empty_cache()


def run_cli(mode):
    parser = build_parser()
    argv = sys.argv[1:]
    if mode == 'random' and any(arg in ('--train_deterministic', '--train-deterministic') for arg in argv):
        parser.error('Random always resamples diffusion noise; remove --train-deterministic')
    if mode == 'finetune' and any(arg in ('--no-train-deterministic', '--no-train_deterministic')
                                  for arg in argv):
        parser.error('Fine-tuning uses fixed diffusion noise; remove --no-train-deterministic')
    args = parser.parse_args(argv)
    args.original_argv = list(sys.argv)
    run(args, mode)
