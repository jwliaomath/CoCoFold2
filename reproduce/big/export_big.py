"""Run official Big with an in-process, read-only cache tap. No package edits."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

from prepare_spec import component_names, read_json, verify_input


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--spec', required=True)
    parser.add_argument('--dest', required=True)
    parser.add_argument('--kit', required=True)
    parser.add_argument('official_args', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    official = args.official_args
    if official[:1] == ['--']:
        official = official[1:]
    if (not official or official[0] != 'pred' or official.count('--mode') != 1
            or official[official.index('--mode') + 1:official.index('--mode') + 2] != ['big']):
        parser.error('Use the official pred --mode big entrypoint')
    # No autoload activation before our wrapper is installed; CLI activates Big.
    if os.environ.get('PROTENIX_V1_OPT') not in (None, ''):
        raise RuntimeError('Unset PROTENIX_V1_OPT; use the explicit --mode big CLI route')
    from export_core import (PIN, component_features, cpu, diffusion_config, pair_piece,
                             plain, save_new, selection, sha256, write_json)
    kit = Path(args.kit).resolve()
    actual = subprocess.check_output(['git', '-C', str(kit), 'rev-parse', 'HEAD'], text=True).strip()
    if actual != PIN:
        raise RuntimeError(f'Unsupported kit commit: {actual}')
    if subprocess.check_output(['git', '-C', str(kit), 'diff', 'HEAD', '--', 'protenix_v1', 'common/opt_core'], text=True).strip():
        raise RuntimeError('Official tracked source has local modifications; inspect before exporting')
    spec = read_json(args.spec)
    component_names(spec)
    dest = Path(args.dest).resolve()
    import protenix_v1_opt
    from protenix_v1_opt import cli, rowpair, stack
    if not Path(protenix_v1_opt.__file__).resolve().is_relative_to(kit):
        raise RuntimeError('Imported Big package does not belong to the pinned checkout')
    from importlib.metadata import version
    if version('protenix') != '1.1.0':
        raise RuntimeError('This adapter requires the pinned Protenix 1.1.0')
    is_worker = rowpair.is_rank_process()
    if is_worker:
        if read_json(dest / 'request.json')['spec'] != spec:
            raise RuntimeError('Worker spec differs from the export request')
    else:
        if official.count('--input') != 1 or official[-1] == '--input':
            parser.error('Supply one --input after pred')
        verify_input(spec, official[official.index('--input') + 1])
        dest.mkdir(parents=True, exist_ok=False)
        write_json(dest / 'request.json', {'spec': spec, 'argv': official, 'kit_commit': actual,
                                         'adapter_sha256': sha256(__file__)})
    # Keep the official launcher/NCCL setup; make every child install the same tap.
    # The official callback receives arguments AFTER the pred verb; restore it.
    rowpair.rank_argv = lambda kit_args: [sys.executable, str(Path(__file__).resolve()),
        '--spec', str(Path(args.spec).resolve()), '--dest', str(dest), '--kit', str(kit), '--', 'pred', *kit_args]
    captured = {'count': 0}
    original_apply = stack.BIG.apply

    def apply_with_export(runner, resolution):
        memory = original_apply(runner, resolution)
        model = runner.model
        original_sampler = model.sample_diffusion

        def sample_with_export(**kw):
            if captured['count']:
                raise RuntimeError('One input / seed / model-seed per export run is required')
            import torch
            features = kw['input_feature_dict']
            from identity import validate_chains
            validate_chains(features, spec['chains'])
            pair = kw['pair_z']
            if pair is None or kw['p_lm'] is None or kw['c_l'] is None:
                raise RuntimeError('Big shared diffusion cache is absent')
            if len(features['asym_id']) != spec['expected_n_token']:
                raise ValueError('Unexpected full-complex token count')
            used = [i for c in spec['components'] for i in c['asym_ids']]
            if len(set(used)) != len(used) or set(used) != set(features['asym_id'].cpu().tolist()):
                raise ValueError('Components must be a complete, disjoint asym_id partition')
            rank, world = rowpair.rank(), rowpair.world_size()
            if world > 1 and not hasattr(pair, 'layout'):
                raise RuntimeError('Expected row-sharded Big pair cache')
            if world > 1 and pair.layout.rank != rank:
                raise RuntimeError('Shard rank mismatch')
            records = []
            with torch.no_grad():
                for comp in spec['components']:
                    tokens, atoms, local_mapping = selection(features, comp['asym_ids'])
                    if len(tokens) != comp['expected_n_token']:
                        raise ValueError(f"Wrong chain selection: {comp['id']}")
                    packet = pair_piece(pair, tokens)
                    packet.update(rank=rank, world=world, component_id=comp['id'])
                    if rank == 0:
                        packet.update(input_feature_dict=component_features(features, tokens, atoms, local_mapping),
                            s_inputs=cpu(kw['s_inputs'].index_select(0, tokens.to(kw['s_inputs'].device))),
                            s_trunk=cpu(kw['s_trunk'].index_select(0, tokens.to(kw['s_trunk'].device))),
                            atom_indices=atoms, source_n_atom=len(features['atom_to_token_idx']))
                    path = dest / f"{comp['id']}.rank{rank}.pt"
                    save_new(path, packet)
                    records.append({'path': path.name, 'sha256': sha256(path)})
                if rank == 0:
                    source_configs = plain(model.configs)
                    diffusion_config(source_configs)  # fail here, not after a costly run
                    common = {'model_state': cpu(kw['denoise_net'].state_dict()),
                              'source_configs': source_configs,
                              'source_noise_schedule': cpu(kw['noise_schedule']),
                              'source_N_sample': kw['N_sample'],
                              'source_enable_efficient_fusion': kw['enable_efficient_fusion'],
                              'cache_present': {k: True for k in ('pair_z', 'p_lm', 'c_l')},
                              'kit_commit': PIN, 'protenix_version': version('protenix'),
                              'world': world}
                    save_new(dest / 'common.pt', common)
                    records.append({'path': 'common.pt', 'sha256': sha256(dest / 'common.pt')})
            captured['count'] += 1
            write_json(dest / f'rank{rank}.captured.json', {'rank': rank, 'world': world, 'files': records})
            print(f'[cocofold-export] rank={rank} component shards saved before diffusion', flush=True)
            # Full-context p_lm/c_l are deliberately not serialized. Component
            # windows are rebuilt by the old decoder in a separate clean process.
            return original_sampler(**kw)

        model.sample_diffusion = sample_with_export
        return memory

    stack.BIG.apply = apply_with_export
    rc = cli.main(official)
    if rc:
        return rc
    if is_worker or rowpair.world_size() == 1:
        # Launcher with n_gpu>1 has no model; the shard markers are checked below.
        n_gpu = int(official[official.index('--n_gpu') + 1]) if '--n_gpu' in official else 1
        if (is_worker or n_gpu == 1) and captured['count'] != 1:
            raise RuntimeError('Official inference finished without invoking the export tap')
    if not is_worker:
        common = __import__('torch').load(dest / 'common.pt', map_location='cpu', weights_only=False)
        for rank in range(common['world']):
            marker = dest / f'rank{rank}.captured.json'
            if not marker.is_file():
                raise RuntimeError(f'Missing export marker: {marker}')
        write_json(dest / 'EXPORT_COMPLETE.json', {'world': common['world'], 'kit_commit': PIN})
    return 0


if __name__ == '__main__':
    sys.exit(main())
