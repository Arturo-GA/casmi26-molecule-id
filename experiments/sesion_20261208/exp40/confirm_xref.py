"""Confirm shortlisted FlavonoidViewer IDs against explicit LMSD record links."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import re

import numpy as np
import requests

from measured import HERE, digest, read, write
from structure_audit import CAT, accept_smiles, frozen_membership

REGEX=re.compile(r'https?://(?:www\.)?metabolomics\.jp/wiki/(FL[A-Z\d]+)',re.I)


def inspect(lmid):
    url=f'https://lipidmaps.org/databases/lmsd/{lmid}'
    try:
        response=requests.get(url,timeout=(10,20))
        response.raise_for_status()
    except requests.RequestException as error:
        return dict(lm_id=lmid,url=url,status=type(error).__name__,viewer_ids=[])
    if lmid not in response.text:
        return dict(lm_id=lmid,url=url,status='missing_lipidmaps_record',viewer_ids=[])
    return dict(lm_id=lmid,url=url,status='read',page_sha256=sha256(response.content).hexdigest(),
                viewer_ids=sorted(set(v.upper() for v in REGEX.findall(response.text))))


def main():
    selection=HERE/'xref_selection.json'
    plan=read(selection)
    candidates=read(HERE/'provisional_structures.json')
    lookup={(r['lm_id'],key):r for key,rows in candidates.items() for r in rows}
    selected=set(plan['missing_raw_structure_candidates_sample'])|set(plan['covered_controls'])
    selected.add('LMPK12130001')
    with ThreadPoolExecutor(4) as pool:
        scans=list(pool.map(inspect,sorted(selected)))
    exact=[]
    for row in scans:
        for identifier in row['viewer_ids']:
            record=lookup.get((row['lm_id'],identifier))
            if record is not None:
                reconstructed=accept_smiles(record['smiles'],record['formula'])
                if reconstructed and reconstructed['raw_key']==record['raw_key']:
                    exact.append(dict(record,key=reconstructed['key'],neutral_mass=reconstructed['neutral_mass']))
    coverage=frozen_membership(exact)
    all_frozen=set.union(*coverage.values())
    parent=coverage['parent_ice']
    pc_mass=np.load(CAT/'casmi26-pubchem-tier/pc_mass.npy',mmap_mode='r',allow_pickle=False)
    pc_keys=np.load(CAT/'pc_ik14.npy',mmap_mode='r',allow_pickle=False)
    if pc_keys.shape!=pc_mass.shape:
        raise ValueError('Frozen PubChem windows do not align')
    for row in exact:
        mass=row['neutral_mass']
        lo,hi=np.searchsorted(pc_mass,[mass*(1-1e-5),mass*(1+1e-5)])
        raw_in_pc=np.isin(pc_keys[lo:hi],np.asarray([row['raw_key'],row['key']],dtype='S14')).any()
        row.update(in_any_frozen_bank=row['key'] in all_frozen,in_parent_ice=row['key'] in parent,
                   frozen_pubchem_window_raw_match=bool(raw_in_pc),frozen_pubchem_mass_window_rows=int(hi-lo))
    write(HERE/'verified_lmsd_crosslinks.json',dict(selection_sha256=digest(selection),links=exact,checked_records=scans,
          catalogue_membership={k:sorted(v) for k,v in coverage.items()},
          outside_all_frozen_banks=sorted({r['key'] for r in exact if not r['in_any_frozen_bank']}),
          outside_parent_ice=sorted({r['key'] for r in exact if not r['in_parent_ice']})))
    print('Exact crosslinks',len(exact),'pages checked',len(scans),flush=True)


if __name__=='__main__':
    main()
