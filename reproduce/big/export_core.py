"""Tensor-only component extraction; no Big/CoCoFold imports or model changes."""
import hashlib
import json
from collections.abc import Mapping
from pathlib import Path

import torch

PIN = 'f4f62fa6592ae4938d49b1757bea0cfeff9f468e'
TOKEN_KEYS = ('asym_id', 'residue_index', 'entity_id', 'sym_id', 'token_index')
ATOM_KEYS = ('ref_pos', 'ref_charge', 'ref_mask', 'ref_element',
             'ref_atom_name_chars', 'ref_space_uid')
OPTIONAL_ATOM_KEYS = ('is_protein', 'is_ligand', 'is_dna', 'is_rna', 'modified_res_mask')


def sha256(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def cpu(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: cpu(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return type(value)(cpu(v) for v in value)
    return value


def plain(value):
    # Protenix uses configuration containers that need not inherit from dict.
    if callable(getattr(value, 'to_dict', None)):
        return plain(value.to_dict())
    if isinstance(value, Mapping):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    return str(value)


def diffusion_config(configs):
    """Read the constructor config, including the first exporter's YAML string.

    Never eval config strings. YAML nodes outside the requested subtree are not
    instantiated, so unrelated Python-tagged values cannot execute constructors.
    Keep the original source_configs in provenance rather than rewriting it.
    """
    if isinstance(configs, str):
        try:
            configs = json.loads(configs)
        except json.JSONDecodeError:
            import yaml
            loader = yaml.SafeLoader(configs)
            try:
                node = loader.get_single_node()
                for key in ('model', 'diffusion_module'):
                    if not isinstance(node, yaml.MappingNode):
                        raise ValueError('Serialized config is not a YAML mapping')
                    matches = [v for k, v in node.value
                               if isinstance(k, yaml.ScalarNode) and k.value == key]
                    if len(matches) != 1:
                        raise ValueError(f'Serialized config must contain exactly one {key}')
                    node = matches[0]
                result = loader.construct_object(node, deep=True)
            except yaml.YAMLError as e:
                raise ValueError('Cannot safely recover diffusion config; retain common.pt for inspection') from e
            finally:
                loader.dispose()
            if not isinstance(result, Mapping):
                raise ValueError('Recovered diffusion config must be a mapping')
            return plain(result)
    configs = plain(configs)
    if not isinstance(configs, Mapping) or not isinstance(configs.get('model'), Mapping):
        raise ValueError('source_configs is not a structured config; retain common.pt for inspection')
    result = configs['model'].get('diffusion_module')
    if not isinstance(result, Mapping):
        raise ValueError('Missing structured model.diffusion_module')
    return plain(result)


def write_json(path, value):
    Path(path).write_text(json.dumps(plain(value), indent=2) + '\n', encoding='utf-8')


def save_new(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    temp = path.with_suffix(path.suffix + '.partial')
    with temp.open('xb') as stream:
        torch.save(value, stream)
    temp.rename(path)


def selection(features, asym_ids):
    asym = features['asym_id'].detach().cpu()
    mapping = features['atom_to_token_idx'].detach().cpu().long()
    if asym.ndim != 1 or mapping.ndim != 1:
        raise ValueError('Exporter requires a single unbatched complex')
    wanted = torch.tensor(asym_ids, dtype=asym.dtype)
    if set(asym_ids) - set(asym.tolist()):
        raise ValueError('Unknown asym_id in component')
    tokens = torch.where(torch.isin(asym, wanted))[0]
    if not tokens.numel() or mapping.min() < 0 or mapping.max() >= len(asym):
        raise ValueError('Empty selection or invalid atom mapping')
    atoms = torch.where(torch.isin(mapping, tokens))[0]
    lookup = torch.full((len(asym),), -1, dtype=torch.long)
    lookup[tokens] = torch.arange(len(tokens))
    local_mapping = lookup[mapping[atoms]]
    if not torch.equal(torch.unique(local_mapping), torch.arange(len(tokens))):
        raise ValueError('Component contains tokens without atoms')
    return tokens, atoms, local_mapping


def component_features(features, tokens, atoms, mapping):
    result = {}
    for keys, ix in ((TOKEN_KEYS, tokens), (ATOM_KEYS, atoms)):
        for key in keys:
            result[key] = cpu(features[key].index_select(0, ix.to(features[key].device)))
    for key, ix in [('restype', tokens)] + [(k, atoms) for k in OPTIONAL_ATOM_KEYS]:
        if key in features:
            result[key] = cpu(features[key].index_select(0, ix.to(features[key].device)))
    result['atom_to_token_idx'] = mapping.clone()
    # relp and atom-local windows are rebuilt in the destination environment.
    return result


def pair_piece(pair, tokens, block_rows=32):
    """Select arbitrary component indices without gathering the global pair.

    PairShard.t is [local_rows, N, C]; its layout.r0/r1 are global row bounds.
    Copy small selected row blocks, then select columns, bounding GPU transient.
    """
    if isinstance(pair, torch.Tensor):
        tensor, start, end, total = pair, 0, pair.shape[0], pair.shape[1]
    else:
        tensor, layout = pair.t, pair.layout
        start, end, total = layout.r0, layout.r1, layout.N
    if tensor.ndim != 3 or tensor.shape[:2] != (end - start, total):
        raise ValueError('Unsupported pair shard layout')
    if tokens.ndim != 1 or not torch.equal(torch.unique(tokens, sorted=True), tokens):
        raise ValueError('Token selection must be sorted and unique')
    if tokens.numel() == 0 or tokens.min() < 0 or tokens.max() >= total:
        raise ValueError('Invalid token indices')
    positions = torch.where((tokens >= start) & (tokens < end))[0]
    output = torch.empty((len(positions), len(tokens), tensor.shape[-1]), dtype=tensor.dtype)
    columns = tokens.to(tensor.device)
    for i in range(0, len(positions), block_rows):
        pos = positions[i:i + block_rows]
        rows = (tokens[pos] - start).to(tensor.device)
        block = tensor.index_select(0, rows).index_select(1, columns)
        output[i:i + len(pos)].copy_(block.detach().cpu())
    return {'positions': positions, 'pair': output, 'bounds': [start, end], 'N': total,
            'tokens': tokens.clone()}


def assemble(pieces, tokens):
    first = pieces[0]['pair']
    result = torch.empty((len(tokens), len(tokens), first.shape[-1]), dtype=first.dtype)
    seen = torch.zeros(len(tokens), dtype=torch.bool)
    for p in pieces:
        pos, value = p['positions'], p['pair']
        if not torch.equal(p['tokens'], tokens):
            raise ValueError('Rank token selections differ')
        if value.dtype != result.dtype or value.shape != (len(pos), len(tokens), result.shape[-1]):
            raise ValueError('Inconsistent rank shard')
        if len(pos) and (pos.min() < 0 or pos.max() >= len(tokens)):
            raise ValueError('Invalid component row positions')
        if len(torch.unique(pos)) != len(pos) or seen[pos].any():
            raise ValueError('Duplicate component rows')
        if not torch.isfinite(value).all():
            raise ValueError('Nonfinite pair features')
        result[pos] = value
        seen[pos] = True
    if not seen.all():
        raise ValueError('Missing component rows')
    return result


def check_weights(source, reference):
    if source.keys() != reference.keys():
        raise ValueError('Diffusion weight keys differ between Big and old cache')
    for key in source:
        a, b = source[key].cpu(), reference[key].cpu()
        if a.shape != b.shape or a.dtype != b.dtype or not torch.equal(a, b):
            raise ValueError(f'Diffusion weight differs: {key}; no automatic conversion')
