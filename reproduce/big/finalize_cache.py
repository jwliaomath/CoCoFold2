"""Convert Big component shards in the existing, unmodified CoCoFold2 environment."""
import argparse
import copy
from pathlib import Path
import sys

import torch

from export_core import PIN, assemble, check_weights, cpu, diffusion_config, plain, save_new, sha256, write_json
from identity import independent_topology, chain_name
from prepare_spec import component_names, read_json
from source_identity import source_identity, validate_partition


def load(path):
    return torch.load(path, map_location='cpu', weights_only=False)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--spec', required=True, type=Path)
    p.add_argument('--shards', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--coco-src', required=True, type=Path)
    p.add_argument('--device', default='cuda:0')
    args = p.parse_args()
    completion = args.shards / 'EXPORT_COMPLETE.json'
    if not completion.is_file():
        raise RuntimeError('Official Big run / export has not completed successfully')
    spec = read_json(args.spec)
    if read_json(args.shards / 'request.json')['spec'] != spec:
        raise ValueError('Conversion spec differs from the original Big export spec')
    complete = read_json(completion)
    world = complete['world']
    if complete.get('kit_commit') != PIN or type(world) is not int or world < 1:
        raise RuntimeError('Unexpected source version')
    names = component_names(spec)
    for rank in range(world):
        marker = read_json(args.shards / f'rank{rank}.captured.json')
        if marker['rank'] != rank or marker['world'] != world:
            raise RuntimeError('Rank metadata mismatch')
        wanted = {f'{name}.rank{rank}.pt' for name in names}
        if rank == 0:
            wanted.add('common.pt')
        if len(marker['files']) != len(wanted) or wanted != {record['path'] for record in marker['files']}:
            raise ValueError(f'Unexpected file list in rank {rank} marker')
        for record in marker['files']:
            if sha256(args.shards / record['path']) != record['sha256']:
                raise RuntimeError('Shard checksum mismatch')
    common = load(args.shards / 'common.pt')
    if (common['kit_commit'], common['protenix_version'], common['world']) != (PIN, '1.1.0', world):
        raise RuntimeError('Common cache provenance does not match the pinned export')
    source_model = diffusion_config(common['source_configs'])
    sys.path.insert(0, str(args.coco_src.resolve()))
    sys.path.insert(0, str((args.coco_src / 'chain_parallel').resolve()))
    from contextual_cache import validate_component_cache
    from prepare_contextual_diffusion_caches import _rebuild_atom_local_state
    from protenix.model.modules.diffusion import DiffusionModule
    from protenix.model.modules.embedders import RelativePositionEncoding
    from importlib.metadata import version
    if version('protenix') != '1.0.2':
        raise RuntimeError('Finalize in the existing protenixv1 (Protenix 1.0.2) environment')
    args.output.mkdir(parents=True, exist_ok=False)
    source = source_identity(args.shards, args.output)
    device = torch.device(args.device)
    reports, partition = [], []
    for comp in spec['components']:
        old = load(comp['reference_cache'])
        if any(k in old for k in ('z_bias', 'z_mul', 'export_sampling', 'coordinate_transform')):
            raise ValueError('Reference must be an initial independent cache, not a trained checkpoint')
        check_weights(common['model_state'], old['model_state'])
        if plain(old['configs'].model.diffusion_module) != source_model:
            write_json(args.output / 'CONFIG_MISMATCH.json', {'big': source_model,
                       'reference': plain(old['configs'].model.diffusion_module)})
            raise RuntimeError('Diffusion constructor configs differ; review CONFIG_MISMATCH.json')
        pieces = [load(args.shards / f"{comp['id']}.rank{r}.pt") for r in range(common['world'])]
        for r, piece in enumerate(pieces):
            if (piece['rank'], piece['world'], piece['component_id']) != (r, common['world'], comp['id']):
                raise ValueError('Component shard identity mismatch')
        packet = pieces[0]
        pair = assemble(pieces, packet['tokens'])
        features = packet['input_feature_dict']
        topology_audit = independent_topology(features, old['input_feature_dict'], comp)
        # Recreate ONLY the selected block's relative-position features. Keep
        # global asym/entity/residue IDs: renumbering them would change semantics.
        rpe = RelativePositionEncoding(**old['configs'].model.relative_position_encoding)
        with torch.no_grad():
            features = rpe.generate_relp(features)
        # The independent reference has LOCAL IDs. Never replace global IDs or
        # relative positions with that cache's local features/conditioning.
        meta = {'schema_version': 1, 'method': 'full_complex_contextual_diagonal_cache',
                'component_id': comp['id'], 'asym_ids': comp['asym_ids'],
                'source_n_token': spec['expected_n_token'], 'source_n_atom': packet['source_n_atom'],
                'component_n_token': len(packet['tokens']), 'component_n_atom': len(packet['atom_indices']),
                'source_token_indices': packet['tokens'].tolist(),
                'source_atom_indices': packet['atom_indices'].tolist(),
                'conditioning_tensor': 'pair_z', 'pairformer_context': 'full_complex',
                'diffusion_scope': 'component_only', 'exact_full_complex_pairformer_diagonal': True,
                'exact_full_complex_diffusion_equivalent': False,
                'atom_local_features_rebuilt': False, 'shared_atom_cache_rebuilt': False}
        meta.update(source)
        partition.append(meta)
        cache = {'pred_dict': {}, 'model_state': common['model_state'],
                 'input_feature_dict': features, 's_inputs': packet['s_inputs'],
                 's_trunk': packet['s_trunk'], 'z_trunk': None, 'pair_z': pair,
                 'p_lm': None, 'c_l': None, 'configs': copy.deepcopy(old['configs']),
                 'noise_schedule': old['noise_schedule'].clone(), 'N_sample': old['N_sample'],
                 'inplace_safe': False, 'enable_efficient_fusion': old.get('enable_efficient_fusion', True),
                 'contextual_split_metadata': meta}
        for key in ('s_inputs', 's_trunk', 'noise_schedule'):
            if not torch.isfinite(cache[key]).all():
                raise ValueError(f'Nonfinite {key}')
        cache['big_export_metadata'] = {
            'kit_commit': PIN, 'source_protenix_version': common['protenix_version'],
            'destination_protenix_version': version('protenix'), 'world': common['world'],
            'reference_cache': comp['reference_cache'], 'reference_sha256': sha256(comp['reference_cache']),
            'reference_kind': 'independent; used only for identity/weight checks and decoder settings',
            'topology_audit': topology_audit,
            'native_chain_to_original': {chain_name(c['asym_id']): c['original_chain'] for c in comp['chains']},
            'source_configs': common['source_configs'],
            'source_noise_schedule': common['source_noise_schedule'].tolist(),
            'decode_settings_policy': 'reference cache schedule/configs; exact diffusion weights verified',
            'full_context_atom_cache_saved': False, 'component_atom_cache_rebuilt': True}
        module = DiffusionModule(**cache['configs'].model.diffusion_module).to(device).eval().requires_grad_(False)
        module.load_state_dict(cache['model_state'], strict=True)
        _rebuild_atom_local_state(cache, module, device)
        validate_component_cache(cache, require_atom_local=True)
        for key in ('p_lm', 'c_l'):
            if not torch.isfinite(cache[key]).all():
                raise ValueError(f'Nonfinite rebuilt {key}')
        path = args.output / f"{comp['id']}_big_contextual_diffusion_data.pth"
        save_new(path, cpu(cache))
        reports.append({'component': comp['id'], 'cache': str(path.resolve()), 'sha256': sha256(path),
                        'tokens': meta['component_n_token'], 'atoms': meta['component_n_atom'],
                        'decode_steps': len(cache['noise_schedule']) - 1,
                        'p_lm_shape': list(cache['p_lm'].shape), 'c_l_shape': list(cache['c_l'].shape)})
        del module, old, pieces, packet, pair, cache, features
        if device.type == 'cuda':
            torch.cuda.empty_cache()
    validate_partition(partition)
    write_json(args.output / 'CACHE_COMPLETE.json', {'status': 'success', 'components': reports})
    print('Component caches completed:', args.output)


if __name__ == '__main__':
    main()
