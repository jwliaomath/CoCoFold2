"""Audit global contextual IDs against the same atoms in independent blocks."""
import torch

LETTERS = 'ARNDCQEGHILKMFPSTWYV'


def chain_name(i):
    out = ''
    i += 1
    while i:
        i, digit = divmod(i-1,26)
        out = chr(65+digit)+out
    return out


def validate_chains(features, chains):
    asym = features['asym_id'].cpu()
    residue = features['residue_index'].cpu()
    restype = features['restype'].cpu()
    assert asym.ndim == 1 and residue.shape == asym.shape
    if restype.shape != (len(asym),32) or not torch.all(restype.sum(-1)==1) or not torch.all((restype==0)|(restype==1)):
        raise ValueError('Invalid standard protein restype encoding')
    if set(asym.tolist()) != {c['asym_id'] for c in chains}:
        raise ValueError('Unexpected chain IDs')
    observed = list(dict.fromkeys(asym.tolist()))
    if observed != [c['asym_id'] for c in chains]:
        raise ValueError('Unexpected chain order')
    for c in chains:
        indices = torch.where(asym == c['asym_id'])[0]
        if len(indices) != len(c['sequence']) or not torch.equal(indices,torch.arange(indices[0],indices[-1]+1)):
            raise ValueError(f"Chain length/order differs: {c['original_chain']}")
        if not torch.equal(residue[indices],torch.arange(1,len(indices)+1)):
            raise ValueError('Unexpected residue numbering')
        codes = restype[indices].argmax(-1).tolist()
        seq = ''.join(LETTERS[i] if i<20 else '?' for i in codes)
        if seq != c['sequence']:
            raise ValueError(f"Chain sequence differs: {c['original_chain']}")


def independent_topology(new, old, comp):
    """Retain global IDs in new; compare atom identities after explicit ID mapping.

    Global asym/entity/sym numbers need not equal independent local numbers.
    No conditioning tensor or feature in either input is modified.
    """
    validate_chains(new,comp['chains'])
    old = dict(old)
    for k,v in old.items():
        if isinstance(v,torch.Tensor) and k in new:
            while v.ndim > new[k].ndim and v.shape[0] == 1:
                v=v[0]
            old[k]=v.cpu()
    asym = old['asym_id']
    ids = list(dict.fromkeys(asym.tolist()))
    if len(ids) != len(comp['chains']):
        raise ValueError('Independent chain count differs')
    for local,c in zip(ids,comp['chains']):
        if not torch.equal(asym==local,new['asym_id'].cpu()==c['asym_id']):
            raise ValueError('Independent chain order differs')
    for k in ('residue_index','atom_to_token_idx','ref_atom_name_chars','ref_element','restype'):
        if old[k].shape != new[k].shape or not torch.equal(old[k],new[k].cpu()):
            raise ValueError(f'Independent atom/residue topology differs: {k}')
    # Entity partitions must agree even though entity numbers differ globally.
    old_to_new, new_to_old = {}, {}
    for a,b in zip(old['entity_id'].tolist(),new['entity_id'].cpu().tolist()):
        if old_to_new.setdefault(a,b)!=b or new_to_old.setdefault(b,a)!=a:
            raise ValueError('Independent entity partition differs')
    return {'global_asym_to_independent_asym':{str(c['asym_id']):i for i,c in zip(ids,comp['chains'])},
            'entity_ids':'partitions checked; global IDs retained',
            'sym_ids':'global copy IDs retained; independent copy numbers are not substituted'}
