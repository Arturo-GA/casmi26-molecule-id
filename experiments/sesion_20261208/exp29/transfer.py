"""Evaluate frozen Exp19/17 votes using available verified public profiles on CPU."""

from collections import Counter
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from extract import HERE, ROOT, digest, read, write

sys.path.insert(0, str(ROOT/'exp19'))
from prepare import BANK, REPO, RUN, metadata_catalogue
from score_blind import build_fresh_catalogue, by_identity, leaders, rank_source
from sim_core import Catalogue, consensus, make_queries
import run as direct_ice

BLIND=HERE/'blind/casmi_blind_panel.parquet'
CACHE=ROOT/'exp19/catalogue_cache'
OUT=HERE/'transfer'


def cached_profiles(wanted):
    found, files = {}, {}
    prior=read(RUN/'simulation_receipt.json')
    inference=read(RUN/'inference_freeze.json')
    if prior['inference_sha256']!=digest(RUN/'inference_freeze.json') or set(prior['batches'])!=set(inference['batches']):
        raise ValueError('Invalid preceding Exp19 simulation receipt')
    plan=read(CACHE/'plan.json')
    paths=[(RUN/'profiles'/name,record['profiles_sha256'],RUN/'batches'/name,record['input_sha256'])
           for name, record in prior['batches'].items()]
    for path in sorted((CACHE/'profiles').glob('*.receipt.json')):
        item=read(path)
        name=path.name.replace('.receipt.json','.json')
        if item['input_sha256']!=plan['batches'][name]:
            raise ValueError(f'Profile batch differs from its catalogue plan: {name}')
        paths.append((path.with_name(name),item['sha256'],CACHE/'inputs'/name,item['input_sha256']))
    for profiles, expected_profile, inputs, expected_input in paths:
        if digest(inputs)!=expected_input:
            raise ValueError(f'Changed cache input: {inputs}')
        match=wanted.intersection(read(inputs))
        if not match:
            continue
        if digest(profiles)!=expected_profile:
            raise ValueError(f'Changed cached predictions: {profiles}')
        batch=read(profiles)
        if not match.issubset(batch) or set(found).intersection(match):
            raise ValueError('Cached predictions not in exact one-to-one correspondence with inputs')
        found.update({s:batch[s] for s in match})
        files[profiles.relative_to(ROOT).as_posix()]=expected_profile
    return found,files


def fresh_votes(queries, metadata, selection, profiles, isdb):
    windows={mid:rows for mid,rows in selection.items() if rows}
    complete_profiles={s:profiles.get(s) for rows in windows.values() for s in (metadata.smiles[i] for i in rows)}
    failed={row:'missing_cached_triplet' for rows in windows.values() for row in rows
            if complete_profiles[metadata.smiles[row]] is None}
    complete={mid:rows for mid,rows in windows.items() if not any(r in failed for r in rows)}
    if complete:
        bank,new_failed=build_fresh_catalogue(metadata,{'mfsa29':complete},complete_profiles)
        failed.update(new_failed)
    complete={mid:rows for mid,rows in complete.items() if not any(r in failed for r in rows)}
    observed=rank_source({mid:queries[mid] for mid in complete},{'pos':bank}) if complete else rank_source({}, {})
    if observed.groupby('molecule_id').size().to_dict()!={mid:len(rows) for mid,rows in complete.items()}:
        raise ValueError('Unexpected truncation in a claimed complete window')
    fresh=by_identity(observed)
    i,f=leaders(isdb),leaders(fresh)
    agreement={mid:i[mid]['smiles'] for mid in i.keys() & f.keys() if i[mid]['metric_key']==f[mid]['metric_key']}
    tails=consensus(isdb,fresh)
    audit={mid:dict(eligible_rows=len(rows),cached_rows=sum(metadata.smiles[j] in profiles for j in rows),
                    unusable_or_unavailable_rows=sum(j in failed for j in rows),complete=mid in complete,
                    positive_view='pos' in queries[mid][1]) for mid,rows in selection.items()}
    return fresh,agreement,tails,audit


def frozen_three_votes(query_frame,queries,isdb_windows,metadata,direct):
    """Exp17 frozen ungated precursor diagnostic. The native rank-2–5 constraint remains untested."""
    positive=query_frame[query_frame.adduct.eq('[M+H]+') & (query_frame.precursor_mz-direct_ice.PROTON).between(157,500)]
    permitted=set(direct).intersection(positive.molecule_id)
    counts={'mass_domain_queries':int(positive.molecule_id.nunique()),'with_direct_and_mass':len(permitted),
            'same_inferred_formula':0,'encoded_queries':0,'encoded_scans':0}
    if not permitted:
        return {},counts
    source=ROOT/'exp14/competition_candidate'
    sys.path[:0]=[str(ROOT/'exp17/competition_candidate/runtime'),str(source),str(ROOT/'exp11/upstream_mist/src'),
                  str(ROOT/'exp11/site')]
    from consensus_runtime import inferred_formulas, votes
    from run_exp14 import MODEL_HASH, encode
    checkpoint=source/'dataset/mist_msg_aug.ckpt'
    if digest(checkpoint)!=MODEL_HASH:
        raise ValueError('Unverified MIST model')
    ice=Catalogue(metadata.mass,metadata.smiles,metadata.offset,
                  np.load(BANK/'par_mz.npy',mmap_mode='r'),np.load(BANK/'par_w.npy',mmap_mode='r'))
    scope={mid:ctx for mid,ctx in queries.items() if mid in permitted}
    historical=by_identity(rank_source(scope,{'pos':ice}))
    windows=(isdb_windows[isdb_windows.molecule_id.isin(permitted)],historical)
    scans=query_frame[query_frame.molecule_id.isin(permitted)].copy()
    formulas=inferred_formulas(windows,scans)
    counts['same_inferred_formula']=len(formulas)
    eligible=positive[positive.molecule_id.isin(formulas)].copy()
    if eligible.empty:
        return {},counts
    eligible['formula']=eligible.molecule_id.map(formulas)
    encoded,n_scans=encode(eligible,checkpoint,'cpu',OUT)
    counts.update(encoded_queries=len(encoded),encoded_scans=n_scans,weights_sha256=MODEL_HASH)
    return votes(windows,encoded,formulas,{mid:direct_ice.canonical(s) for mid,s in direct.items()}),counts


def predict():
    OUT.mkdir(exist_ok=True)
    stamp=read(BLIND.with_name('blind_manifest.json'))
    if stamp['sha256']!=digest(BLIND):
        raise ValueError('Frozen blind cohort changed')
    frame=pd.read_parquet(BLIND)
    rows=frame.to_dict('records')
    for row in rows:
        row.update(inchikey14=row['molecule_id'],normalized_smiles=None)
    queries,_=make_queries(rows,REPO)
    meta=metadata_catalogue()
    selection={}
    for mid,(mass,views) in queries.items():
        ix=meta.window(mass) if np.isfinite(mass) and 'pos' in views else np.empty(0,dtype=int)
        selection[mid]=ix[meta.offset[ix+1]>meta.offset[ix]].tolist()
    receipt = read(ROOT/'exp01/competition_candidate/isdb_manifest.json')
    for name,expected in receipt['index_sha256'].items():
        if digest(ROOT/'exp01/data'/name)!=expected:
            raise ValueError(f'Changed pinned ISDB index member {name}')
    sys.path.insert(0,str(ROOT/'exp01'))
    from catalogues import load_lotus
    pos=load_lotus('pos')
    neg=load_lotus('neg')
    isdb=by_identity(rank_source(queries,{'pos':pos,'neg':neg}))
    direct_queries=direct_ice.batch_queries(BLIND)
    direct_choice=direct_ice.select(direct_queries,pos)
    wanted={meta.smiles[j] for rr in selection.values() for j in rr}
    wanted.update(r['smiles'] for item in direct_choice.values() if item['status']=='selected' for r in item['candidates'])
    profiles,sources=cached_profiles(wanted)
    fresh,heads,tails,eligibility=fresh_votes(queries,meta,selection,profiles,isdb)
    direct,audit_direct=direct_ice.make_predictions(direct_queries,direct_choice,profiles)
    three,exp17=frozen_three_votes(frame,queries,isdb,meta,direct)
    write(OUT/'eligibility.json',eligibility)
    write(OUT/'heads.json',heads)
    write(OUT/'exp09.json',dict(proposals=direct,audit=audit_direct))
    write(OUT/'exp17.json',dict(provisional_identity_votes=three,eligibility=exp17,native_rank_gate_verified=False))
    for name,ranks in (('isdb',isdb),('fresh',fresh),('tail',tails)):
        ranks.to_parquet(OUT/f'{name}.parquet',index=False)
    candidate_keys={mid:sorted({v for j in rr if (v:=direct_ice.canonical(meta.smiles[j]))}) for mid,rr in selection.items()}
    write(OUT/'eligible_parent_keys.json',candidate_keys)
    write(OUT/'blinded_freeze.json',dict(panel=stamp,protocol_sha256=digest(HERE/'protocol.json'),
          predictor_sha256=digest(Path(__file__)), exact_exp19_runtime_sha256=digest(ROOT/'exp19/score_blind.py'),
          isdb_index_sha256=receipt['sha256'],cache_sources_sha256=sources,unique_needed_profiles=len(wanted),
          available_profiles=sum(v is not None for v in profiles.values()),
          artifacts={f.name:digest(f) for f in OUT.iterdir() if f.name not in ('blinded_freeze.json','report.json')}))
    print('Blind votes',len(heads),'Exp09',len(direct),'Exp17 before base gate',len(three),flush=True)


def score():
    receipt=read(OUT/'blinded_freeze.json')
    if any(digest(OUT/name)!=expected for name,expected in receipt['artifacts'].items()):
        raise ValueError('One or more blind artifacts changed')
    if digest(Path(__file__))!=receipt['predictor_sha256'] or digest(HERE/'protocol.json')!=receipt['protocol_sha256']:
        raise ValueError('Frozen transfer scorer or protocol changed')
    cohort=read(HERE/'cohort_manifest.json')
    if digest(HERE/'labels.json')!=cohort['labels_sha256'] or digest(BLIND)!=receipt['panel']['sha256']:
        raise ValueError('Results and labels do not refer to the same frozen cohort')
    labels={r['molecule_id']:r for r in read(HERE/'labels.json')}
    decisions=read(OUT/'eligibility.json')
    supports=read(OUT/'eligible_parent_keys.json')
    head=read(OUT/'heads.json')
    direct=read(OUT/'exp09.json')
    third=read(OUT/'exp17.json')
    isdb=pd.read_parquet(OUT/'isdb.parquet')
    fresh=pd.read_parquet(OUT/'fresh.parquet')
    tail=pd.read_parquet(OUT/'tail.parquet')
    tail['metric_key']=tail.smiles.map(direct_ice.canonical)
    isdb_hits={r.molecule_id for r in isdb.itertuples(index=False) if r.metric_key==labels[r.molecule_id]['truth_metric_key']}
    common={mid for mid,r in labels.items() if mid in isdb_hits and r['truth_metric_key'] in supports[mid]}
    heads_exact={mid for mid,s in head.items() if direct_ice.canonical(s)==labels[mid]['truth_metric_key']}
    def support(frame):
        return sum(r.metric_key==labels[r.molecule_id]['truth_metric_key'] for r in frame.itertuples(index=False))
    counts={'molecules':len(labels),'with_historical_parent_window':sum(r['eligible_rows']>0 for r in decisions.values()),
            'complete_fresh_windows':sum(r['complete'] for r in decisions.values()),
            'missing_cached_profiles_windows':sum(r['eligible_rows']>0 and not r['complete'] for r in decisions.values()),
            'truth_in_historical_parent_window':sum(r['truth_metric_key'] in supports[mid] for mid,r in labels.items()),
            'truth_in_complete_fresh_window':sum(decisions[mid]['complete'] and r['truth_metric_key'] in supports[mid]
                                                 for mid,r in labels.items()),
            'truth_in_isdb_mass_window':len(isdb_hits),
            'truth_in_both_candidate_windows':len(common),
            'truth_in_both_with_complete_fresh_window':sum(decisions[mid]['complete'] for mid in common),
            'isdb_unique_positive_heads_exact':support(isdb[isdb.rank_high.eq(1)&isdb.score.gt(0)]),
            'fresh_unique_positive_heads_exact':support(fresh[fresh.rank_high.eq(1)&fresh.score.gt(0)]),
            'exp19_head_agreements':len(head),'exp19_head_agreements_exact':len(heads_exact),
            'tail_candidate_groups':tail.molecule_id.nunique(),'tail_exact_identities':support(tail),
            'exp09_status':dict(Counter(r['status'] for r in direct['audit'])),
            'exp09_agreement_count':len(direct['proposals']),
            'exp09_agreement_exact':sum(direct_ice.canonical(s)==labels[mid]['truth_metric_key']
                                        for mid,s in direct['proposals'].items()),
            'exp17_blind_before_base_rank_gate':third['eligibility'],
            'exp17_possible_promotions_before_base_rank_gate':len(third['provisional_identity_votes']),
            'paired_baseline_available':False,'chemotypes':cohort['chemotype']}
    counts['by_chemotype']={category:dict(molecules=len(ids),
                                         complete_fresh_windows=sum(decisions[mid]['complete'] for mid in ids),
                                         truths_in_both_candidate_windows=len(ids&common),
                                         exp19_head_agreements=len(ids&head.keys()),
                                         exp19_head_agreements_exact=len(ids&heads_exact))
                            for category in sorted({r['category'] for r in labels.values()})
                            if (ids:={mid for mid,r in labels.items() if r['category']==category})}
    write(OUT/'report.json',counts)
    print(counts,flush=True)


if __name__=='__main__':
    {'predict':predict,'score':score}[sys.argv[1]]()
