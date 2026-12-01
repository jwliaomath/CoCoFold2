"""Content identity for a distributed export; no fictional full-cache file."""
import hashlib
import json
from pathlib import Path


def validate_partition(metas):
    for total_key, indices_key in (('source_n_token', 'source_token_indices'),
                                   ('source_n_atom', 'source_atom_indices')):
        totals = {meta[total_key] for meta in metas}
        indices = sorted(index for meta in metas for index in meta[indices_key])
        if len(totals) != 1 or indices != list(range(next(iter(totals)))):
            raise ValueError(f'Incomplete/overlapping partition: {indices_key}')


def source_identity(shards, output):
    def read(name): return json.loads((shards/name).read_text())
    complete=read('EXPORT_COMPLETE.json')
    request=read('request.json')
    ranks=[]
    for rank in range(complete['world']):
        marker=read(f'rank{rank}.captured.json')
        if marker['rank']!=rank or marker['world']!=complete['world']:
            raise ValueError('Source rank metadata mismatch')
        for item in marker['files']:
            if Path(item['path']).name!=item['path'] or len(item['sha256'])!=64:
                raise ValueError('Invalid source shard record')
        ranks.append(marker)
    payload={'identity_kind':'big_distributed_export_manifest_sha256',
             'request':request,'export_complete':complete,'ranks':ranks}
    encoded=(json.dumps(payload,sort_keys=True,indent=2)+'\n').encode()
    path=output/'SOURCE_EXPORT_MANIFEST.json'
    path.write_bytes(encoded)
    return {'source_cache':str(path.resolve()),'source_cache_sha256':hashlib.sha256(encoded).hexdigest(),
            'source_cache_identity_kind':payload['identity_kind']}
