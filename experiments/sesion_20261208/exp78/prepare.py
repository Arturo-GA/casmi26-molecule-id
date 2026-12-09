"""Prepare a blind FraGNNet complement to the frozen Exp64 top 25."""

from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import file_digest, sha256
import json
from math import isfinite
from pathlib import Path
import re

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
PANELS={
    'rypar':('exp03/panel','exp03/base531/results','FT','HCD'),
    'ciead':('exp03/panel/ciead','exp03/base531/ciead/results','QTOF','CID'),
    'myco':('exp07/myco_panel','exp07/base531/results','QTOF','CID'),
}
ADDUCTS={'[M+H]+':1.007276466621,'[M-H]-':-1.007276466621}


def digest(path):
    with path.open('rb') as file:
        return file_digest(file,'sha256').hexdigest()


def read(path):
    return json.loads(path.read_bytes())


@lru_cache(maxsize=80_000)
def structure(smi):
    mol=Chem.MolFromSmiles(smi)
    if mol is None or len(Chem.GetMolFrags(mol))!=1 or Chem.GetFormalCharge(mol)!=0 or mol.GetNumHeavyAtoms()>60:
        return None
    return Descriptors.ExactMolWt(mol),Chem.MolToSmiles(mol,isomericSmiles=True)


def choose_views(path):
    rows=defaultdict(list)
    for r in pd.read_parquet(path).itertuples(index=False):
        if r.adduct not in ADDUCTS or not 120<=r.precursor_mz<=900:
            continue
        raw=str(r.collision_energy_orig)
        ce=re.match(r'^[+-]?\d+(?:\.\d+)?(?: eV \(absolute\))?$',raw)
        if ce is None:
            continue
        energy=abs(float(raw.split()[0]))
        if not 0<energy<=100:
            continue
        peaks=sorted((float(x),float(y)) for x,y in zip(r.ms2_mzs,r.ms2_normalized_intensities,strict=True)
                     if isfinite(x) and isfinite(y) and 10<=x<=r.precursor_mz+0.5 and y>0)
        if sum(x<r.precursor_mz-1 for x,_ in peaks)<5:
            continue
        rows[r.molecule_id].append(dict(precursor=float(r.precursor_mz),adduct=r.adduct,ace=energy,
                                       spectrum_id=r.spectrum_id,peaks=peaks))
    return {mid:min(vs,key=lambda v:(-len(v['peaks']),v['spectrum_id'])) for mid,vs in rows.items()}


def window(evidence, sources, precursor, adduct, base):
    choices={}
    for source, records in sources.items():
        for row in records.itertuples(index=False):
            choices.setdefault(row.metric_key,[]).append((row.smiles, int(row.rank),source))
    for row in evidence.itertuples(index=False):
        ranks=[int(r) for r in (row.main_rank,row.prefusion_rank,row.engine2_rank,row.pubchem_rank) if pd.notna(r) and r>0]
        choices.setdefault(row.metric_key,[]).append((row.smiles,min(ranks,default=100),'evidence'))
    candidates={}
    for key, group in choices.items():
        if key in base and key!=base[-1]:
            continue
        valid=[]
        for smiles, rank, source in group:
            item=structure(smiles)
            if item is None:
                continue
            mass,smi=item
            ppm=abs(mass+ADDUCTS[adduct]-precursor)/precursor*1e6
            if ppm<=10:
                valid.append((rank,ppm,source,smi))
        if valid:
            rank,ppm,source,smi=min(valid)
            candidates[key]=(smi,rank,ppm,source)
    outside=sorted((v[1],v[2],key,v[0]) for key,v in candidates.items() if key not in base)
    if len(outside)<3:
        return {}
    candidates_out={key:smi for _,_,key,smi in outside[:8]}
    if base[-1] in candidates:
        candidates_out[base[-1]]=candidates[base[-1]][0]
    return candidates_out


def main():
    RDLogger.DisableLog('rdApp.*')
    inputs={}
    def track(path):
        path=ROOT/path
        inputs[str(path.relative_to(ROOT)).replace('\\','/')]=digest(path)
        return path

    controls=read(track('exp64/blind.json'))
    frozen=read(track('exp64/freeze.json'))
    assert inputs['exp64/blind.json']==frozen['blind']
    out, counters=[],{}
    for panel,(spectra_dir,replay,inst,frag) in PANELS.items():
        spectra=track(f'{spectra_dir}/blind/casmi_blind_panel.parquet')
        assert inputs[f'{spectra_dir}/blind/casmi_blind_panel.parquet']==frozen['inputs'][f'{spectra_dir}/blind/casmi_blind_panel.parquet']
        views=choose_views(spectra)
        evidence=pd.read_parquet(track(f'{replay}/frozen_candidate_evidence.parquet')).groupby('molecule_id')
        sources={s:pd.read_parquet(track(f'exp01/results/novel/{panel}_{s}_ranked.parquet')).groupby('molecule_id') for s in ('ice','lotus')}
        dimensions=Counter()
        entries=defaultdict(list)
        for mid, scan in views.items():
            dimensions[f"eligible_view_{scan['adduct']}"]+=1
            common=list(dict.fromkeys(controls[panel][mid]['actual']['frnet_ice_tail']))[:25]
            if len(common)<25 or mid not in evidence.groups:
                dimensions['without_full_baseline_or_evidence']+=1
                continue
            by_source={s:g.get_group(mid) for s,g in sources.items() if mid in g.groups}
            candidates=window(evidence.get_group(mid),by_source,scan['precursor'],scan['adduct'],common)
            if not candidates:
                continue
            dimensions[f"outside_window_{scan['adduct']}"]+=1
            same_adduct=[(other, v) for other,v in views.items() if other!=mid and v['adduct']==scan['adduct']]
            if not same_adduct:
                continue
            donor_id,donor=min(same_adduct,key=lambda item:(abs(item[1]['precursor']-scan['precursor']),
                                                          abs(item[1]['ace']-scan['ace']),item[0]))
            offset=scan['precursor']-donor['precursor']
            if abs(offset)>15:
                continue
            shifted=[(x+offset,y) for x,y in donor['peaks'] if 10<=x+offset<=scan['precursor']+0.5]
            if sum(x<scan['precursor']-1 for x,_ in shifted)<5:
                continue
            dimensions[f"eligible_donor_{scan['adduct']}"]+=1
            entries[scan['adduct']].append(dict(molecule_id=mid,panel=panel,precursor=scan['precursor'],
                                               adduct=scan['adduct'],ace=scan['ace'],instrument=inst,frag_mode=frag,
                                               spectrum_id=scan['spectrum_id'],donor_id=donor_id,donor_offset=offset,
                                               real=scan['peaks'],donor=shifted,candidates=candidates,baseline=common))
        for adduct in ADDUCTS:
            selected=sorted(entries[adduct],key=lambda row:sha256(('Exp78:'+row['molecule_id']).encode()).digest())[:6]
            dimensions[f'selected_{adduct}']=len(selected)
            out.extend(selected)
        counters[panel]=dimensions
    value=dict(protocol='exp78/v1',queries=out,hashes=inputs,census=counters)
    path=HERE/'inputs.json'
    content=(json.dumps(value,sort_keys=True,allow_nan=False)+'\n').encode()
    if path.exists() and path.read_bytes()!=content:
        raise ValueError('The blind inputs are already frozen and differ')
    path.write_bytes(content)
    print(counters,len(out),sum(len(x['candidates']) for x in out),digest(path),flush=True)


if __name__=='__main__':
    main()
