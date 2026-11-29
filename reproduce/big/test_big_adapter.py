"""CPU regressions for the Big launcher, tensor slicing and metadata repair."""

import ast
import copy
from hashlib import sha256 as hash_bytes
import importlib.metadata
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

import export_big
from export_core import PIN, assemble, pair_piece, sha256, write_json
from identity import LETTERS, independent_topology, validate_chains
from prepare_spec import make_spec, read_json, verify_input
from repair_partition_metadata import equal


def make_inputs(root):
    msa = root / 'example.a3m'
    msa.write_text('>query\nARN\n', encoding='utf-8')
    second_msa = root / 'second.a3m'
    second_msa.write_text('>query\nDQ\n', encoding='utf-8')
    path = root / 'full input.json'
    write_json(path, [{'name': 'synthetic', 'sequences': [
        {'proteinChain': {'sequence': 'ARN', 'count': 2, 'unpairedMsaPath': str(msa)}},
        {'proteinChain': {'sequence': 'DQ', 'count': 2, 'unpairedMsaPath': str(second_msa)}},
    ]}])
    case = dict(expected_n_token=10, full_chain_order=['A', 'B', 'a', 'c'], components=[
        {'id': 'first', 'chains': ['A', 'c'], 'expected_n_token': 5},
        {'id': 'second', 'chains': ['B', 'a'], 'expected_n_token': 5},
    ])
    case['chain_sequence_sha256'] = {
        name: hash_bytes(seq.encode('utf-8')).hexdigest()
        for name, seq in zip(case['full_chain_order'], ('ARN', 'ARN', 'DQ', 'DQ'), strict=True)
    }
    cache = root / 'existing independent.pth'
    cache.write_bytes(b'placeholder; shape validation is checked separately')
    caches = {component['id']: cache for component in case['components']}
    return case, path, caches, msa


def test_spec_checks_copy_order_partition_and_input_identity(tmp_path):
    case, full_input, caches, msa = make_inputs(tmp_path)
    spec = make_spec(case, full_input, caches)
    assert [row['asym_ids'] for row in spec['components']] == [[0, 3], [1, 2]]
    assert spec['components'][0]['reference_cache'] == spec['components'][1]['reference_cache']
    verify_input(spec, full_input)
    swapped = copy.deepcopy(case)
    swapped['full_chain_order'] = ['A', 'a', 'B', 'c']
    with pytest.raises(ValueError, match='recorded chain order'):
        make_spec(swapped, full_input, caches)
    overlapping = copy.deepcopy(case)
    overlapping['components'][1]['chains'] = ['A', 'a']
    with pytest.raises(ValueError, match='complete disjoint partition'):
        make_spec(overlapping, full_input, caches)
    msa.write_text('>changed\nARN\n', encoding='utf-8')
    with pytest.raises(ValueError, match='MSA changed'):
        verify_input(spec, full_input)
    msa.write_text('>wrong query\nDQ\n', encoding='utf-8')
    with pytest.raises(ValueError, match='MSA query differs'):
        make_spec(case, full_input, caches)


def test_eight_shards_slice_noncontiguous_columns_with_empty_ranks():
    full = torch.arange(16 * 16 * 3, dtype=torch.float32).reshape(16, 16, 3)
    tokens = torch.tensor([0, 1, 8, 9, 15])
    pieces = []
    for start in range(0, 16, 2):
        layout = SimpleNamespace(r0=start, r1=start + 2, N=16)
        pieces.append(pair_piece(SimpleNamespace(t=full[start:start + 2], layout=layout), tokens))
    assert any(len(piece['positions']) == 0 for piece in pieces)
    assert torch.equal(assemble(pieces, tokens), full[tokens][:, tokens])
    with pytest.raises(ValueError, match='Duplicate component rows'):
        assemble([*pieces, pieces[0]], tokens)


def test_global_to_independent_atom_identity():
    chains = [dict(asym_id=3, original_chain='B', sequence='AR'),
              dict(asym_id=7, original_chain='J', sequence='NV')]
    features = {
        'asym_id': torch.tensor([3, 3, 7, 7]), 'residue_index': torch.tensor([1, 2, 1, 2]),
        'restype': torch.nn.functional.one_hot(torch.tensor([LETTERS.index(c) for c in 'ARNV']), 32),
        'entity_id': torch.tensor([10, 10, 15, 15]), 'sym_id': torch.tensor([1, 1, 2, 2]),
        'atom_to_token_idx': torch.arange(4).repeat_interleave(2), 'ref_element': torch.arange(8),
        'ref_atom_name_chars': torch.arange(32).reshape(8, 4),
    }
    old = copy.deepcopy(features)
    old['asym_id'] = torch.tensor([0, 0, 1, 1])
    old['entity_id'] = torch.tensor([0, 0, 1, 1])
    old['sym_id'] = torch.zeros(4, dtype=torch.long)
    original = copy.deepcopy(features)
    independent_topology(features, old, {'chains': chains})
    assert all(torch.equal(features[key], original[key]) for key in features)
    old['ref_atom_name_chars'][0, 0] += 1
    with pytest.raises(ValueError, match='ref_atom_name_chars'):
        independent_topology(features, old, {'chains': chains})
    features['restype'][0] = features['restype'][1]
    with pytest.raises(ValueError, match='sequence differs'):
        validate_chains(features, chains)


def test_parent_to_eight_worker_command(tmp_path, monkeypatch):
    case, full_input, caches, _ = make_inputs(tmp_path)
    kit = tmp_path / 'kit'
    kit.mkdir()
    spec = tmp_path / 'spec.json'
    write_json(spec, make_spec(case, full_input, caches))
    worker = False
    seen = []
    rowpair = SimpleNamespace(is_rank_process=lambda: worker)
    stack = SimpleNamespace(BIG=SimpleNamespace(apply=lambda *args: None))
    argv = ['pred', '--mode', 'big', '--n_gpu', '8', '--input', str(full_input),
            '--cycle', '10', '--step', '5']

    def main_cli(options):
        nonlocal worker
        assert options == argv
        if worker:
            seen.append(options)
            return 23
        for _ in range(8):
            child = rowpair.rank_argv(options[1:])
            with monkeypatch.context() as patch:
                patch.setattr(sys, 'argv', child[1:])
                worker = True
                try:
                    assert export_big.main() == 23
                finally:
                    worker = False
        return 23

    package = SimpleNamespace(__file__=str(kit / 'package.py'), cli=SimpleNamespace(main=main_cli),
                              rowpair=rowpair, stack=stack)
    monkeypatch.setitem(sys.modules, 'protenix_v1_opt', package)
    monkeypatch.setattr(importlib.metadata, 'version', lambda _: '1.1.0')
    monkeypatch.setattr(subprocess, 'check_output', lambda cmd, **kw: PIN if 'rev-parse' in cmd else '')
    monkeypatch.delenv('PROTENIX_V1_OPT', raising=False)
    monkeypatch.setattr(sys, 'argv', ['export_big.py', '--kit', str(kit), '--spec', str(spec),
                                     '--dest', str(tmp_path / 'shards'), '--', *argv])
    assert export_big.main() == 23
    assert len(seen) == 8


def trainer_validator():
    """Load the real partition check without importing GPU runtime dependencies."""
    source = Path(__file__).resolve().parents[2] / 'src' / 'chain_parallel' / 'parallel_runtime.py'
    node = next(node for node in ast.parse(source.read_text(encoding='utf-8')).body
                if isinstance(node, ast.FunctionDef) and node.name == 'validate_partition')
    import json
    scope = {'json': json}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(source), 'exec'), scope)
    return scope['validate_partition']


def test_repair_keeps_frozen_payload_and_satisfies_trainer(tmp_path):
    source = tmp_path / 'legacy'
    caches = source / 'caches'
    initial_cifs = source / 'initial_cifs'
    caches.mkdir(parents=True)
    initial_cifs.mkdir()
    shards = tmp_path / 'shards'
    shards.mkdir()
    spec_path = tmp_path / 'spec.json'
    spec = {'components': [{'id': f'block{index}', 'asym_ids': [index], 'expected_n_token': 1}
                           for index in range(7)]}
    write_json(spec_path, spec)
    write_json(shards / 'request.json', {'spec': spec})
    write_json(shards / 'EXPORT_COMPLETE.json', {'world': 2, 'kit_commit': PIN})
    for rank in range(2):
        write_json(shards / f'rank{rank}.captured.json', {'rank': rank, 'world': 2,
                   'files': [{'path': f'rank{rank}.pt', 'sha256': str(rank) * 64}]})
    rows, decoded, reports = [], [], []
    for index, comp in enumerate(spec['components']):
        name = comp['id']
        meta = {'component_id': name, 'asym_ids': [index], 'component_n_token': 1,
                'source_n_token': 7, 'source_n_atom': 14, 'source_token_indices': [index],
                'source_atom_indices': [2 * index, 2 * index + 1]}
        cache = caches / f'{name}_big_contextual_diffusion_data.pth'
        torch.save({'contextual_split_metadata': meta, 'pair_z': torch.ones(1, 1, 4),
                    'p_lm': torch.zeros(2, 2, 3), 'configs': {'x': (1, 2)}}, cache)
        row = dict(component=name, cache=str(cache), sha256=sha256(cache))
        rows.append(row)
        record = {**row, 'status': 'success'}
        for key in ('native_cif', 'original_chain_cif'):
            path = initial_cifs / f'{name}_{key}.cif'
            path.write_text(f'Unchanged coordinates {name}', encoding='utf-8')
            record[key] = str(path)
        decoded.append(record)
        reports.append({'contextual': meta, 'global_atom_keys': [(name, 1, 'CA'), (name, 1, 'N')],
                        'star': {'sha256': 'same'}, 'n_particles': 1, 'stacks_identity': {}, 'n_atoms': 2})
    write_json(caches / 'CACHE_COMPLETE.json', {'status': 'success', 'components': rows})
    write_json(initial_cifs / 'DECODE_COMPLETE.json', {'status': 'success', 'components': decoded})
    (source / 'SUCCESS').touch()
    validate = trainer_validator()
    with pytest.raises(ValueError, match='complete disjoint'):
        validate(reports)
    original_shas = {path: sha256(path) for path in source.rglob('*') if path.is_file()}
    output = tmp_path / 'repaired'
    subprocess.run([sys.executable, str(Path(__file__).with_name('repair_partition_metadata.py')),
                    '--spec', str(spec_path), '--shards', str(shards), '--source', str(source),
                    '--output', str(output)], check=True)
    assert (output / 'SUCCESS').is_file()
    new_rows = read_json(output / 'caches' / 'CACHE_COMPLETE.json')['components']
    for row, report in zip(new_rows, reports, strict=True):
        path = Path(row['cache'])
        new = torch.load(path, weights_only=False)
        old = torch.load(caches / path.name, weights_only=False)
        meta = new.pop('contextual_split_metadata')
        report['contextual'] = meta
        old.pop('contextual_split_metadata')
        equal(old, new)
        assert sha256(meta['source_cache']) == meta['source_cache_sha256']
        assert sha256(path) == row['sha256']
    validate(reports)
    assert original_shas == {path: sha256(path) for path in source.rglob('*') if path.is_file()}
    for path in initial_cifs.glob('*.cif'):
        assert path.read_bytes() == (output / 'initial_cifs' / path.name).read_bytes()
