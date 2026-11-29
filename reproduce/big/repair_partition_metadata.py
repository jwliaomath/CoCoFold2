"""Repair missing provenance only, in NEW files; no inference or training."""
import argparse
from pathlib import Path
import shutil

import numpy as np
import torch

from export_core import plain, sha256, write_json
from prepare_spec import component_names, read_json
from source_identity import source_identity, validate_partition


def equal(a,b,path='cache'):
    if isinstance(a,torch.Tensor):
        if not isinstance(b,torch.Tensor) or a.dtype!=b.dtype or a.shape!=b.shape or not torch.equal(a,b):
            raise ValueError(f'Payload changed: {path}')
    elif isinstance(a,dict):
        if not isinstance(b,dict) or a.keys()!=b.keys(): raise ValueError(f'Keys changed: {path}')
        for k in a: equal(a[k],b[k],path+'.'+str(k))
    elif isinstance(a,(list,tuple)):
        if type(a)!=type(b) or len(a)!=len(b): raise ValueError(f'List changed: {path}')
        for i,(x,y) in enumerate(zip(a,b)): equal(x,y,path+f'[{i}]')
    elif isinstance(a,np.ndarray):
        if not np.array_equal(a,b): raise ValueError(f'Array changed: {path}')
    elif plain(a)!=plain(b): raise ValueError(f'Value changed: {path}')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('spec','shards','source','output'):
        p.add_argument('--'+key,type=Path,required=True)
    args=p.parse_args()
    if args.output.exists(): raise FileExistsError('Use a NEW output directory')
    if not (args.source/'SUCCESS').is_file(): raise ValueError('Original finalize/decode did not succeed')
    spec=read_json(args.spec)
    request=read_json(args.shards/'request.json')
    if request['spec']!=spec: raise ValueError('Source export spec differs')
    names=component_names(spec)
    original=read_json(args.source/'caches/CACHE_COMPLETE.json')
    decoded=read_json(args.source/'initial_cifs/DECODE_COMPLETE.json')
    if original['status']!='success' or decoded['status']!='success': raise ValueError('Missing original completion')
    rows={r['component']:r for r in original['components']}
    if len(original['components'])!=len(names) or set(rows)!=set(names): raise ValueError('Incomplete component list')
    if {r['component'] for r in decoded['components']}!=set(rows): raise ValueError('Incomplete original decode')
    args.output.mkdir(parents=True)
    caches=args.output/'caches';caches.mkdir()
    source=source_identity(args.shards,caches)
    metas=[];new_rows=[]
    for comp in spec['components']:
        name=comp['id'];oldpath=args.source/'caches'/f'{name}_big_contextual_diffusion_data.pth'
        if sha256(oldpath)!=rows[name]['sha256']: raise ValueError(f'Original cache changed: {name}')
        old=torch.load(oldpath,map_location='cpu',weights_only=False)
        meta=old['contextual_split_metadata']
        if meta['component_id']!=name or meta['asym_ids']!=comp['asym_ids'] or meta['component_n_token']!=comp['expected_n_token']:
            raise ValueError(f'Component identity mismatch: {name}')
        if meta.get('source_cache_sha256') not in (None,source['source_cache_sha256']):
            raise ValueError('Existing source identity conflicts; refusing replacement')
        oldmeta=dict(meta)
        meta.update(source)
        dst=caches/oldpath.name
        torch.save(old,dst)
        restored=torch.load(dst,map_location='cpu',weights_only=False)
        equal(old,restored)  # Every tensor/config/scalar matches after roundtrip.
        expectedmeta={**oldmeta,**source}
        equal(expectedmeta,restored['contextual_split_metadata'])
        metas.append(dict(meta))
        row={**rows[name],'cache':str(dst.resolve()),'sha256':sha256(dst)}
        new_rows.append(row)
        print('Verified metadata-only repair:',name,flush=True)
        del old,restored
    validate_partition(metas)
    if {m['source_cache_sha256'] for m in metas}!={source['source_cache_sha256']}:
        raise ValueError('Source identity is not shared')
    write_json(caches/'CACHE_COMPLETE.json',{'status':'success','components':new_rows})
    shutil.copytree(args.source/'initial_cifs',args.output/'initial_cifs')
    byname={r['component']:r for r in new_rows}
    for record in decoded['components']:
        name=record['component'];record.update(cache=byname[name]['cache'],sha256=byname[name]['sha256'])
        for key in ('native_cif','original_chain_cif'):
            record[key]=str((args.output/'initial_cifs'/Path(record[key]).name).resolve())
        record['decode_reused_after_metadata_only_repair']=True
        write_json(args.output/'initial_cifs'/f'{name}_decode.json',record)
    decoded['provenance_note']='CIFs copied unchanged from successful original decode; all cache payloads roundtrip-checked; only source metadata added. No new decode run.'
    write_json(args.output/'initial_cifs/DECODE_COMPLETE.json',decoded)
    write_json(args.output/'REPAIR_COMPLETE.json',dict(status='success',original_finalize=str(args.source),
        source_identity=source,n_components=len(metas),n_tokens=metas[0]['source_n_token'],
        n_atoms=metas[0]['source_n_atom'],scope='source metadata only; original caches preserved'))
    (args.output/'SUCCESS').touch()
    print('Use FINALIZE_DIR='+str(args.output))


if __name__=='__main__': main()
