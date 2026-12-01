"""Decode each new cache through unmodified CoCoFold2 get_pdb helpers. No training."""
import argparse
from pathlib import Path
import sys

import numpy as np
import torch

from export_core import sha256, write_json
from identity import chain_name, validate_chains
from prepare_spec import component_names, read_json


def main():
    ap=argparse.ArgumentParser()
    for flag in ('spec','caches','output','coco-src'): ap.add_argument('--'+flag,type=Path,required=True)
    ap.add_argument('--device',default='cuda:0'); ap.add_argument('--seed',type=int,default=42)
    args=ap.parse_args()
    sys.path.insert(0,str(args.coco_src.resolve()))
    sys.path.insert(0,str((args.coco_src/'chain_parallel').resolve()))
    from get_pdb import _decode_aligned_global
    from randomness import resolve_seeds
    from cache_structure import structure_from_cache, export_structure
    from contextual_cache import validate_component_cache
    spec = read_json(args.spec)
    names = component_names(spec)
    complete = read_json(args.caches / 'CACHE_COMPLETE.json')
    records = complete['components']
    if complete['status'] != 'success' or len(records) != len(names) or {c['component'] for c in records} != set(names):
        raise ValueError('Incomplete cache conversion')
    hashes = {r['component']: r['sha256'] for r in records}
    args.output.mkdir(parents=True,exist_ok=False)
    device=torch.device(args.device)
    records=[]
    for comp in spec['components']:
        name=comp['id']; cachepath=args.caches/f'{name}_big_contextual_diffusion_data.pth'
        if sha256(cachepath)!=hashes[name]: raise ValueError('Final cache checksum mismatch')
        cache=torch.load(cachepath,map_location='cpu',weights_only=False)
        validate_component_cache(cache,require_atom_local=True)
        validate_chains(cache['input_feature_dict'],comp['chains'])
        # Same fp32-conditioning decode check used by the successful 6ZBH pilot.
        # No on-disk dtype change is made to the exported cache.
        for key in ('s_inputs','s_trunk','pair_z','z_trunk','p_lm','c_l','noise_schedule'):
            if isinstance(cache.get(key),torch.Tensor): cache[key]=cache[key].float()
        seeds=resolve_seeds(argparse.Namespace(seed=args.seed,diffusion_seed=args.seed,
                             data_seed=None,rng_mode='legacy'),'export',cache)
        coords=_decode_aligned_global(cache,device,seeds,replay=False).cpu().float().numpy()
        if not np.isfinite(coords).all(): raise ValueError('Nonfinite decoded coordinates')
        topology,topology_report=structure_from_cache(cache['input_feature_dict'],name=name)
        native=args.output/f'{name}_big_contextual_initial_prediction'
        export_structure(topology,coords,str(native),'cif')
        mapping={chain_name(c['asym_id']):c['original_chain'] for c in comp['chains']}
        if {c.name for c in topology[0]} != set(mapping): raise ValueError('Unexpected native chain IDs')
        original=topology.clone()
        for chain in original[0]: chain.name=mapping[chain.name]
        # Chain renaming only: identical coordinates and traversal order.
        original_path=args.output/f'{name}_big_contextual_original_chain_ids'
        export_structure(original,coords,str(original_path),'cif')
        records.append(dict(component=name,cache=str(cachepath),sha256=hashes[name],
            native_cif=str(native)+'.cif',original_chain_cif=str(original_path)+'.cif',
            native_chain_to_original=mapping,topology=topology_report,
            seed=args.seed,decode_steps=len(cache['noise_schedule'])-1,
            coordinates='unplaced; no reference/map fit applied',status='success'))
        write_json(args.output/f'{name}_decode.json',records[-1])
        print('Decoded:',name,coords.shape,flush=True)
        del cache,coords,topology,original
        torch.cuda.empty_cache()
    write_json(args.output/'DECODE_COMPLETE.json',dict(status='success',seed=args.seed,
        scope='all requested caches decoded into finite initial CIFs; no training or backward run',components=records))


if __name__=='__main__': main()
