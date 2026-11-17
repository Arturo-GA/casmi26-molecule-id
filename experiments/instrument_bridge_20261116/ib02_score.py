"""Distinct exact1a1 objectives for original similarity and target mass support."""
import collections
import json
import math
from pathlib import Path
import sys
import time
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];OUT=HERE/'data/ib02';TOL=.01
sys.path.insert(0,str(ROOT/'experiments/pubchem_membership_20261116'))
import check_membership as limits
import numpy as np
from scipy.optimize import linear_sum_assignment

def match(source_mz,source_i,target_mz,target_i):
    ns,nt=len(source_mz),len(target_mz)
    if nt==0:return dict(status='no_target_peaks',source_peaks=ns,target_peaks=0)
    assert ns*nt<=5_000_000,'Mass-assignment matrix cap exceeded; no truncation'
    ti=np.asarray(target_i,float);ti=ti/ti.sum()
    si=np.asarray(source_i,float);si=si/si.sum() if len(si) else si
    allowed=np.abs(np.asarray(source_mz)[:,None]-np.asarray(target_mz)[None,:])<=TOL
    if ns:
        cosine_weights=np.where(allowed,np.sqrt(si[:,None]*ti[None,:]),0.)
        a,b=linear_sum_assignment(cosine_weights,maximize=True);good=allowed[a,b]
        cosine=float(cosine_weights[a[good],b[good]].sum());cos_n=int(good.sum())
        # Different objective: only TARGET intensity, no source weight.
        coverage_weights=np.where(allowed,ti[None,:],0.)
        ca,cb=linear_sum_assignment(coverage_weights,maximize=True);valid=allowed[ca,cb]
        sa,tb=ca[valid],cb[valid];fraction=float(ti[tb].sum())
        assert len(set(sa))==len(sa) and len(set(tb))==len(tb)
    else:cosine=0.;cos_n=0;sa=np.array([],int);tb=np.array([],int);fraction=0.
    missing=np.ones(nt,dtype=bool);missing[tb]=False;unmatched=np.asarray(target_mz)[missing]
    missing_weight=ti[missing];ceiling=math.sqrt(max(0.,fraction))
    assert -1e-10<=fraction<=1+1e-10 and 0<=cosine<=ceiling+1e-10
    bins=[0,50,100,200,400,float('inf')];by_mass={}
    for left,right in zip(bins,bins[1:]):by_mass[f'{left}_{right}']=float(missing_weight[(unmatched>=left)&(unmatched<right)].sum())
    return dict(status='valid',original_cosine=cosine,target_intensity_coverage=fraction,
        target_unreachable_intensity=1-fraction,reweighting_cosine_ceiling=ceiling,oracle_reweighting_headroom=ceiling-cosine,
        source_peaks=ns,target_peaks=nt,original_cosine_matched_peaks=cos_n,coverage_matched_peaks=len(tb),
        target_unmatched_peaks=int(missing.sum()),admissible_mass_edges=int(allowed.sum()),
        source_nodes_multiple_targets=int((allowed.sum(axis=1)>1).sum()),target_nodes_multiple_sources=int((allowed.sum(axis=0)>1).sum()),
        adjacent_source_windows_overlap=int((np.diff(np.sort(source_mz))<=2*TOL).sum()),
        unmatched_intensity_mass_bins=by_mass,unmatched_target_mz=unmatched.tolist(),unmatched_target_l1=missing_weight.tolist())

def checks():
    r=match(np.array([100.,100.018]),np.array([.0001,.9999]),np.array([100.009,100.027]),np.array([.9,.1]))
    assert r['original_cosine_matched_peaks']==1 and r['coverage_matched_peaks']==2
    assert r['target_intensity_coverage']==1 and r['reweighting_cosine_ceiling']==1
    p=match(np.array([100.,200.]),np.array([1.,2.]),np.array([100.,200.]),np.array([1.,2.]))
    assert abs(p['original_cosine']-1)<1e-12 and abs(p['target_intensity_coverage']-1)<1e-12
    c=match(np.array([100.]),np.array([1.]),np.array([100.,100.005]),np.array([.1,.9]))
    assert c['coverage_matched_peaks']==1 and abs(c['target_intensity_coverage']-.9)<1e-12
    e=match(np.array([]),np.array([]),np.array([100.]),np.array([1.]))
    assert e['original_cosine']==e['target_intensity_coverage']==0
    assert match(np.array([]),np.array([]),np.array([]),np.array([]))['status']=='no_target_peaks'
    return dict(status='passed',distinct_objectives_witness=True,perfect_match=True,empty_cases=True,collision_one_to_one=True)

def main():
    cpu=time.process_time();wall=time.monotonic();resources=limits.resource_limits()
    import pyarrow as pa
    import pyarrow.parquet as pq
    pa.set_cpu_count(1);pa.set_io_thread_count(1)
    auditfreeze=json.loads((HERE/'IB02_AUDIT_FREEZE.json').read_text());prior=auditfreeze['cumulative_cpu_seconds']
    def guard():limits.memory();assert prior+time.process_time()-cpu<600
    assert limits.digest(OUT/'audit.json')==auditfreeze['audit_sha256']
    assert limits.digest(OUT/'selection.json')==auditfreeze['selection_sha256']
    assert not (HERE/'IB02_SCORE_FREEZE.json').exists(),'Preserve scored run'
    selection=json.loads((OUT/'selection.json').read_text());audit=json.loads((OUT/'audit.json').read_text())
    blocks={r['metric_key14']:r['scaffold_block_sha256'] for r in pq.read_table(HERE/'data/canonical_pair_metadata.parquet',columns=['metric_key14','scaffold_block_sha256'],use_threads=False).to_pylist()}
    test=checks();cache={};records=[]
    def load(rid):
        if rid not in cache:
            path=OUT/'arrays'/f'row_{rid}.npz';assert limits.digest(path)==audit['rows'][str(rid)]['array_sha256']
            with np.load(path,allow_pickle=False) as f:cache[rid]=(f['mz'].copy(),f['intensity'].copy())
        return cache[rid]
    def precursor_profile(mz,ii,prec):
        norm=ii/ii.sum();fragment=mz<prec-.5;near=np.abs(mz-prec)<=.02
        return dict(fragment_intensity=float(norm[fragment].sum()),precursor_near_intensity=float(norm[near].sum()),
            other_positive_intensity=float(norm[~(fragment|near)].sum()))
    for paudit in audit['pairs']:
        if not paudit['included']:continue
        pi=paudit['pair_index'];p=selection['pairs'][pi];sid=paudit['source_row'];tid=paudit['target_row']
        sr=selection['rows'][str(sid)];tr=selection['rows'][str(tid)];sm,si=load(sid);tm,ti=load(tid)
        for representation in ['fragment','complete']:
            sk=sm<sr['precursor_mz']-.5 if representation=='fragment' else np.ones(len(sm),bool)
            tk=tm<tr['precursor_mz']-.5 if representation=='fragment' else np.ones(len(tm),bool)
            result=match(sm[sk],si[sk],tm[tk],ti[tk])
            records.append(dict(pair_index=pi,metric_key14=p['metric_key14'],scaffold_block_sha256=blocks[p['metric_key14']],arm=p['arm'],kind=paudit['kind'],representation=representation,
                source_row=sid,target_row=tid,source=sr['source'],source_instrument=sr['instrument'],target_source=tr['source'],target_instrument=tr['instrument'],
                adduct=sr['adduct'],polarity=sr['polarity'],source_ce_ev=sr['ce_ev'],target_ce_ev=tr['ce_ev'],
                source_precursor_profile=precursor_profile(sm,si,sr['precursor_mz']),target_precursor_profile=precursor_profile(tm,ti,tr['precursor_mz']),**result))
        guard()
    path=OUT/'per_pair_scores.json';path.write_text(json.dumps(records,indent=2)+'\n',encoding='utf-8')
    freeze=dict(status='scores_frozen',scores_sha256=limits.digest(path),audit_sha256=limits.digest(OUT/'audit.json'),
        selection_sha256=limits.digest(OUT/'selection.json'),protocol_sha256=limits.digest(HERE/'IB02_PROTOCOL.txt'),
        code_sha256=limits.digest(Path(__file__)),synthetic_checks=test,fit_only=True,heldout_rows_materialized=0,
        cpu_seconds=time.process_time()-cpu,cumulative_cpu_seconds=prior+time.process_time()-cpu)
    (HERE/'IB02_SCORE_FREEZE.json').write_text(json.dumps(freeze,indent=2)+'\n',encoding='utf-8')
    measures=['original_cosine','target_intensity_coverage','target_unreachable_intensity','reweighting_cosine_ceiling','oracle_reweighting_headroom']
    def stats(rr):
        valid=[r for r in rr if r['status']=='valid'];assert len({r['metric_key14'] for r in valid})==len(valid)
        return dict(pairs_requested=len(rr),valid_identities=len(valid),no_target_peaks=len(rr)-len(valid),
            scaffold_blocks=len({r['scaffold_block_sha256'] for r in valid}),
            values={m:dict(mean=float(np.mean([r[m] for r in valid])),median=float(np.median([r[m] for r in valid])),
                min=min(r[m] for r in valid),max=max(r[m] for r in valid)) for m in measures} if valid else {},
            precursor_profile_mean={side:{m:float(np.mean([r[side+'_precursor_profile'][m] for r in valid])) for m in ['fragment_intensity','precursor_near_intensity','other_positive_intensity']} for side in ['source','target']} if valid else {},
            identities_with_ambiguous_matching=sum(r['source_nodes_multiple_targets']>0 or r['target_nodes_multiple_sources']>0 for r in valid))
    summaries={}
    for representation in ['fragment','complete']:
        for kind in ['correct','wrong']:
            for arm in ['comparable','matched_changed','changed_only']:
                rr=[r for r in records if r['representation']==representation and r['kind']==kind and r['arm']==arm]
                summaries['|'.join([representation,kind,arm])]=stats(rr)
    contrasts={}
    for representation in ['fragment','complete']:
        good={r['pair_index']:r for r in records if r['representation']==representation and r['kind']=='correct' and r['status']=='valid'}
        bad={r['pair_index']:r for r in records if r['representation']==representation and r['kind']=='wrong' and r['status']=='valid'}
        for arm in ['comparable','matched_changed','changed_only']:
            ids=sorted(i for i in good.keys()&bad.keys() if good[i]['arm']==arm)
            contrasts[representation+'|correct_minus_wrong|'+arm]=dict(identities=len(ids),mean_differences={m:float(np.mean([good[i][m]-bad[i][m] for i in ids])) for m in measures} if ids else {})
        ca={r['metric_key14']:r for r in good.values() if r['arm']=='comparable'};ch={r['metric_key14']:r for r in good.values() if r['arm']=='matched_changed'}
        kk=ca.keys()&ch.keys();assert all(ca[k]['source_row']==ch[k]['source_row'] for k in kk)
        contrasts[representation+'|changed_minus_comparable']=dict(identities=len(kk),same_source_row=True,
            mean_differences={m:float(np.mean([ch[k][m]-ca[k][m] for k in kk])) for m in measures} if kk else {})
    strata=[]
    for tag in sorted({(r['representation'],r['kind'],r['arm'],r['source'],r['source_instrument'],r['target_source']) for r in records}):
        rr=[r for r in records if (r['representation'],r['kind'],r['arm'],r['source'],r['source_instrument'],r['target_source'])==tag]
        strata.append(dict(representation=tag[0],kind=tag[1],arm=tag[2],source=tag[3],instrument=tag[4],target_source=tag[5],**stats(rr)))
    summary=dict(status='complete_fit_only_representation_ceiling',selection=json.loads((HERE/'IB02_SELECTION_FREEZE.json').read_text()),
        audit={k:v for k,v in auditfreeze.items() if k not in ['array_sha256_manifest','resources']},summaries=summaries,contrasts=contrasts,
        source_instrument_strata=strata,fit_only=True,heldout_rows_materialized=0,independent_of_base_training=False,
        inference='Oracle mass-support/reweighting capacity, not a trained reconstruction or identification improvement; incorrect-control coverage is limited.',
        new_model_trained=False,predictor_efficacy_established=False,gpu=False,cloud_cost_usd=0,tests=test,
        cpu_seconds=time.process_time()-cpu,cumulative_cpu_seconds=prior+time.process_time()-cpu,
        wall_seconds=time.monotonic()-wall,memory=limits.memory(),resources=resources,score_freeze_sha256=limits.digest(HERE/'IB02_SCORE_FREEZE.json'))
    guard();(HERE/'IB02_summary.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status=summary['status'],fragment_correct={k:v for k,v in summaries.items() if k.startswith('fragment|correct')},
        contrasts={k:v for k,v in contrasts.items() if k.startswith('fragment')},cumulative_cpu_seconds=summary['cumulative_cpu_seconds'],memory=summary['memory'])),flush=True)
if __name__=='__main__':main()
