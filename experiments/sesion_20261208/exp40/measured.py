"""Audit original measured flavonoid standards withheld from prior CASMI panels."""

from collections import Counter, defaultdict
from hashlib import file_digest
from math import isfinite
from pathlib import Path
import json
import re
import sys

import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'exp03/panel'))
from build import ADDUCTS, TRAIN, read_mgf, read_rypar, reference_census, structure, train_census

RY=ROOT/'exp03/panel/raw/rypar.mgf'
PH={mode:HERE/f'PhenolicsDB_{mode}.mgf' for mode in ('Positive','Negative')}
PREVIOUS={
    'rypar': 'exp03/panel/labels.json',
    'ciead': 'exp03/panel/ciead/labels.json',
    'myco': 'exp07/myco_panel/labels.json',
    'mfsa0': 'exp18/mfsa_panel/labels.json',
    'mfsa': 'exp29/labels.json',
    'lichen_esters': 'exp03/panel/lichen_esters/labels.json',
}


def digest(path,algorithm='sha256'):
    with path.open('rb') as handle:
        return file_digest(handle,algorithm).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def write(path,value):
    path.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')


def records():
    for m,mz,intensity in read_rypar(RY):
        kind=m.get('COMPOUND_CLASS','')
        comments=m.get('COMMENT','')
        if kind=='Reference Standard' and 'CONFIDENCE standard compound' in comments:
            origin='rypar_standard'
        elif kind.startswith('Isolated from ') and 'Isolated and confirmed by NMR' in comments:
            origin='rypar_isolate'
        else:
            continue
        yield dict(track=origin,source_id=m['FEATURE_ID'],name=m['NAME'],smiles=m.get('SMILES'),
                   raw_key=m.get('INCHIKEY'),adduct=m.get('ADDUCT'),precursor=m.get('PEPMASS'),
                   mslevel=m.get('MSLEVEL'),instrument=m.get('INSTRUMENT'),energy=m.get('COLLISION_ENERGY'),
                   origin=kind,mz=mz,intensity=intensity)
    for file_mode,path in PH.items():
        for m,mz,intensity in read_mgf(path):
            mode=m.get('IONMODE')
            if mode!=file_mode or m.get('LIBRARYQUALITY')!='1':
                continue
            energy=re.search(r'\b(\d+(?:\.\d+)?)\s*eV\b',m.get('NAME',''))
            yield dict(track='phenolics_original',source_id=f"{file_mode}_{m['SCANS']}",name=m.get('NAME'),
                       smiles=m.get('SMILES'),raw_key=m.get('INCHI'),
                       adduct='[M+H]+' if mode=='Positive' else '[M-H]-',precursor=m.get('PEPMASS'),
                       mslevel=m.get('MSLEVEL'),instrument='LC-ESI-QTOF',energy=energy[1] if energy else None,
                       origin='Original PhenolicsDB measured standard; adduct verified by mode and exact mass',
                       mz=mz,intensity=intensity)


def main():
    if digest(RY,'md5')!='cfd02785d4c7400fdd06f59fb4580112':
        raise ValueError('Rypar source hash changed')
    sizes=defaultdict(Counter)
    formula_to_keys=defaultdict(set)
    accepted=defaultdict(list)
    for row in records():
        track=row['track']
        result=sizes[track]
        result['source_spectra']+=1
        if row['adduct'] not in ADDUCTS or row['mslevel']!='2':
            result['unsupported_adduct_or_level']+=1
            continue
        raw,key,formula,mass=structure(row['smiles'])
        if key is None or (row['raw_key'] and row['raw_key'] not in ('N/A','NA') and raw[:14]!=row['raw_key'][:14]):
            result['unverified_structure']+=1
            continue
        measured=float(row['precursor'] or 0.)
        theoretical=mass+ADDUCTS[row['adduct']][1]
        if not isfinite(measured) or abs(measured-theoretical)>theoretical*1e-5:
            result['precursor_discrepancy']+=1
            continue
        peaks=[(x,y) for x,y in zip(row['mz'],row['intensity'],strict=True)
               if isfinite(x) and isfinite(y) and 0<x<measured-1.5 and y>0]
        if len(peaks)<3:
            result['low_measured_fragment_count']+=1
            continue
        result['passing_spectra']+=1
        row.update(precursor=measured,smiles=row['smiles'],raw_key=raw[:14])
        formula_to_keys[formula].add(key)
        accepted[key].append((track,row,{},raw[:14]))
    train,train_receipt=train_census(formula_to_keys,accepted)
    known,known_receipt=reference_census(formula_to_keys)
    prior={name:{r.get('truth_metric_key') or r['key'] for r in read(ROOT/file)}
           for name,file in PREVIOUS.items()}
    mirror={structure(row.get('SMILES'))[1] for row,_,_ in read_mgf(ROOT/'exp03/panel/raw/PHENOLICSDB.mgf')}
    survivors={}
    exposure={}
    for key,items in accepted.items():
        panels=[name for name,keys in prior.items() if key in keys]
        exposure[key]=dict(train=key in train,reference=dict(known[key]),past_panels=panels,
                           tracks=sorted({t for t,_,_,_ in items}),phenolics_gnps_mirror=key in mirror)
        if key not in train and not known[key] and not panels:
            survivors[key]=[row for _,row,_,_ in items]
    for track,counts in sizes.items():
        keys={key for key,t in exposure.items() if track in t['tracks']}
        counts['usable_identities']=len(keys)
        counts['identities_in_train']=sum(k in train for k in keys)
        counts['identities_in_frozen_references']=sum(bool(known[k]) for k in keys)
        counts['identities_in_past_panels']=sum(bool(exposure[k]['past_panels']) for k in keys)
        counts['unexposed_identities']=len(keys&survivors.keys())
        if track=='phenolics_original':
            counts['identities_in_gnps_mirror']=len(keys&mirror)
    write(HERE/'measured_audit.json',dict(counts=sizes,exposure=exposure,
          sources={str(p.relative_to(ROOT)):digest(p) for p in [RY,*PH.values()]},train_sha256=digest(TRAIN),
          train_census=train_receipt,reference_sha256=known_receipt,protocol_sha256=digest(HERE/'protocol.json'),
          past_panel_hashes={p:digest(ROOT/file) for p,file in PREVIOUS.items()}))
    if survivors:
        write(HERE/'copy_audit_pending.json',survivors)
    print({k:dict(v) for k,v in sizes.items()},flush=True)


if __name__=='__main__':
    main()
