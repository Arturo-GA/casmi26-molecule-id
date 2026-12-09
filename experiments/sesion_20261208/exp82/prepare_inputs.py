"""Freeze the Exp79 ICEBERG union with Exp78's observed views and donor controls."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

from rdkit import RDLogger

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
EXP78 = ROOT / 'exp78'
sys.path.insert(0, str(EXP78))
from prepare import ADDUCTS, PANELS, choose_views, digest, read, structure

INPUTS = HERE / 'inputs.json'
CASE_MANIFEST = 'exp79/schedule.json'
CASE_SHA256 = '5a94a883291e446906dcf282633901a7500649d2578f72b2efdd2e3a41f0472e'


def dag_filename(smiles):
    return f"{int(sha256(smiles.encode()).hexdigest()[:14],16)}.pkl.bz2"


def paired_view(mid, view, views):
    donors = [(other, scan) for other, scan in views.items() if other != mid and scan['adduct'] == view['adduct']]
    if not donors:
        return None
    donor_id, donor = min(donors, key=lambda item: (abs(item[1]['precursor']-view['precursor']),
                                                    abs(item[1]['ace']-view['ace']), item[0]))
    offset = view['precursor'] - donor['precursor']
    if abs(offset) > 15:
        return None
    shifted = [(x+offset,y) for x,y in donor['peaks'] if 10<=x+offset<=view['precursor']+0.5]
    if sum(x<view['precursor']-1 for x,_ in shifted)<5:
        return None
    return dict(donor_id=donor_id, donor_offset=offset, donor=shifted)


def mass_match(smiles, precursor, adduct):
    rec = structure(smiles)
    if rec is None:
        return None, 'structure'
    mass, canonical = rec
    if abs(mass+ADDUCTS[adduct]-precursor)/precursor*1e6 > 10:
        return None, 'mass'
    return canonical, None


def freeze():
    RDLogger.DisableLog('rdApp.*')
    source = ROOT / CASE_MANIFEST
    if digest(source) != CASE_SHA256:
        raise ValueError('The Exp79 schedule differs from its frozen SHA256')
    schedule = read(source)
    hashes = {CASE_MANIFEST:CASE_SHA256, 'exp78/prepare.py':digest(EXP78/'prepare.py')}
    queries, census = [], {}
    for panel, (directory, _, inst, frag) in PANELS.items():
        relative = f'{directory}/blind/casmi_blind_panel.parquet'
        path = ROOT / relative
        hashes[relative] = digest(path)
        if hashes[relative] != schedule['sources'][relative]:
            raise ValueError(f'Frozen panel differs for {panel}')
        views = choose_views(path)
        counts = Counter()
        for mid, case in sorted(schedule['cases'][panel].items()):
            baseline = case['base']
            smiles = dict(case['universe'])
            assert 0<len(baseline)<=25 and len(baseline)==len(set(baseline))
            assert len(smiles)==len(case['universe']) and set(smiles)==set(baseline)|set(case['ice'])
            omissions = sorted((k for k,r in case['ice'].items() if k not in baseline and 0<r<=25),
                               key=lambda k:(case['ice'][k],k))
            assert len(omissions)==len(set(case['ice'])-set(baseline))
            entry = dict(molecule_id=mid,panel=panel,baseline=baseline,schedule_omissions=omissions,
                         mass_eligible_omissions=[],candidates={},ready=False,adduct=None,
                         tail_status='without_view',instrument=inst,frag_mode=frag)
            counts['queries']+=1
            counts['schedule_omissions']+=len(omissions)
            if mid not in views:
                entry['reason']='no_exp78_view'
                counts[entry['reason']]+=1
                queries.append(entry)
                continue
            view = views[mid]
            entry.update({k:view[k] for k in ('adduct','precursor','ace','spectrum_id')},real=view['peaks'])
            counts['valid_exp78_view']+=1
            kept={}
            for key in omissions:
                canonical, reason = mass_match(smiles[key],view['precursor'],view['adduct'])
                if canonical is None:
                    counts[f'omissions_rejected_{reason}']+=1
                else:
                    kept[key]=canonical
            counts['mass_eligible_omissions']+=len(kept)
            entry['mass_eligible_omissions']=list(kept)
            if len(baseline)==25:
                key=baseline[24]
                canonical, why=mass_match(smiles[key],view['precursor'],view['adduct'])
                entry['tail_status']=f'failed_{why}' if why else 'eligible'
                if canonical is not None:
                    kept[key]=canonical
            else:
                entry['tail_status']='no_rank_25'
            paired = paired_view(mid,view,views)
            if paired is None:
                entry['reason']='no_exp78_donor'
            else:
                counts['valid_exp78_view_and_donor']+=1
                entry.update(paired)
                entry['candidates']=kept
                if len(set(kept.values())) != len(kept):
                    raise ValueError(f'Non-distinct molecular representations in {panel}/{mid}')
                if not kept:
                    entry['reason']='no_mass_eligible_candidate'
                else:
                    entry['reason']='scheduled'
                    entry['ready']=True
                    counts['candidate_pairs']+=len(kept)
                    counts['paired_omissions']+=len(entry['mass_eligible_omissions'])
                    counts['paired_tail_slots']+=entry['tail_status']=='eligible'
                    counts[f"scheduled_{view['adduct']}"]+=1
            counts[entry['reason']]+=1
            queries.append(entry)
        census[panel]=counts
    unique = set(s for q in queries for s in q['candidates'].values())
    archived_dags = EXP78/'dag_cpu'
    counts = dict(queries=len(queries), scheduled=sum(q['ready'] for q in queries),
                  candidate_pairs=sum(len(q['candidates']) for q in queries), unique_graphs=len(unique),
                  reused_exp78_graphs=sum((archived_dags/dag_filename(s)).is_file() for s in unique))
    content = dict(protocol='Exp82/1',hashes=hashes,census=census,counts=counts,queries=queries)
    raw=(json.dumps(content,sort_keys=True,allow_nan=False)+'\n').encode()
    if INPUTS.exists() and INPUTS.read_bytes()!=raw:
        raise ValueError('Frozen Exp82 input differs')
    INPUTS.write_bytes(raw)
    print(json.dumps(dict(counts=counts,census=census,inputs_sha256=digest(INPUTS))),flush=True)


if __name__=='__main__':
    freeze()
