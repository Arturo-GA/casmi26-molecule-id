"""Independent rank/selection/metric replay; numerical audit, never refitting."""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[name]='1'
from pathlib import Path
from datetime import datetime,timezone
import json,hashlib,time,collections
import numpy as np,pandas as pd,pyarrow as pa
from scipy.stats import rankdata
pa.set_cpu_count(1);pa.set_io_thread_count(1)
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
R10=ROOT/'experiments/r10_r8_confirmation_0479_gpu'
ARMS=('fp','fp_mass16','fp_isomer','mass','acquisition','scratch')
ALPHAS=(0.,.05,.10,.20,.35,.50)
NAMES=('mrr25','top1','top3','recall25','recall_pool')
START=time.monotonic();REPORT={'status':'RUNNING','pins':0,'rankings':0,'bootstrap_columns':0,'external_review':False}

def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def load(p):
    with np.load(p,allow_pickle=False) as z:return {k:z[k] for k in z.files}
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def pin(p,digest):
    assert sha(p)==digest,('hash',str(p));REPORT['pins']+=1
def same(a,b):np.testing.assert_allclose(a,b,atol=2e-12,rtol=0)
def log(event):print(json.dumps(dict(event=event,seconds=round(time.monotonic()-START,2))),flush=True)

def rr(order,truth):
    REPORT['rankings']+=1
    if truth<0:return np.zeros(5),0
    rank=order.tolist().index(truth)+1
    return np.array([1/rank if rank<=25 else 0.,rank==1,rank<=3,rank<=25,1.]),rank

def ranking(pool,values,arm,alpha):
    result=list(range(len(pool['identities'])))
    if pool['protected'] or alpha==0:return np.array(result,int)
    groups=collections.defaultdict(list)
    for i,item in enumerate(pool['identities']):
        if item['supported']:groups[item['formula'] if arm in ('fp_isomer','permuted_isomer') else '*'].append(i)
    for slots in groups.values():
        ranks=rankdata(-np.asarray(values)[slots],method='average')
        blend={s:(1-alpha)/(4+j)+alpha/(3+ranks[j]) for j,s in enumerate(slots)}
        updated=sorted(slots,key=lambda s:(-blend[s],s))
        for slot,candidate in zip(slots,updated):result[slot]=candidate
    return np.array(result,int)

def ci(matrix,groups):
    if matrix.ndim==1:matrix=matrix[:,None]
    names,codes=np.unique(groups,return_inverse=True);counts=np.bincount(codes)
    totals=np.column_stack([np.bincount(codes,weights=column) for column in matrix.T])
    rng=np.random.default_rng(37037);draw=[]
    for _ in range(50):
        indexes=rng.integers(len(names),size=(100,len(names)))
        mult=np.array([np.bincount(row,minlength=len(names)) for row in indexes])
        draw.append((mult@totals)/(mult@counts)[:,None])
    REPORT['bootstrap_columns']+=matrix.shape[1]
    return np.percentile(np.concatenate(draw),[2.5,97.5],axis=0).T

def raw_scores(pools,features,data):
    reps=pd.read_parquet(HERE/'inputs/representations.parquet')
    packed=np.load(HERE/'inputs/fingerprints.npy')
    logits={a:np.load(HERE/f'predictions/{a}_query_logits.npy',mmap_mode='r') for a in ('pretrained','acquisition','scratch')}
    max_error=0.;checks=0
    for q,pool in enumerate(pools):
        arrays=[];group_fp=[];query_rows=np.flatnonzero(data['query']==q)
        for item in pool['identities']:
            indices=item['representations'];x=np.unpackbits(packed[indices],axis=1).astype(float)
            fp=x@np.asarray(logits['pretrained'][q],float)
            acquisition=x@np.asarray(logits['acquisition'][q],float);scratch=x@np.asarray(logits['scratch'][q],float)
            ppm=np.array([min(abs(float(reps.mass.iloc[rep])-data['neutral'][s])/data['precursor'][s]*1e6 for s in query_rows) for rep in indices])
            arrays.append((fp,ppm,acquisition,scratch));group_fp.append(max(fp))
        valid=np.array([item['supported'] for item in pool['identities']]);values=np.array(group_fp)[valid]
        scale=max(1.,float(np.percentile(values,75)-np.percentile(values,25))) if len(values)>1 else 1.
        same(scale,features['scale'][q]);lo,hi=features['offsets'][q:q+2]
        actual={a:[] for a in ARMS}
        for fp,ppm,acquisition,scratch in arrays:
            actual['fp'].append(max(fp));actual['fp_isomer'].append(max(fp))
            actual['fp_mass16'].append(max(fp-16*scale*np.square(ppm/20)))
            actual['mass'].append(-min(ppm));actual['acquisition'].append(max(acquisition));actual['scratch'].append(max(scratch))
        for arm in ARMS:
            error=float(np.max(np.abs(actual[arm]-features[arm][lo:hi])))
            assert error<1e-7,(q,arm,error);max_error=max(max_error,error);checks+=len(actual[arm])
    REPORT['raw_component_scores_recomputed']=checks;REPORT['raw_score_max_error']=max_error

def main():
    freeze=read(HERE/'RUN_FREEZE.json');state=read(HERE/'state.json')
    for name,digest in freeze['files'].items():pin(ROOT/name,digest)
    pin(HERE/'RESULTS.json',state['results_sha256']);pin(HERE/'RUN_FREEZE.json',state['freeze_sha256'])
    pf=read(HERE/'prediction_freeze.json')
    for name,digest in pf['files'].items():pin(HERE/'predictions'/name,digest)
    sf=read(HERE/'score_freeze.json')
    for name,digest in sf['files'].items():pin(HERE/'predictions'/name,digest)
    selection=read(HERE/'selection/selection.json')
    pin(HERE/'score_freeze.json',selection['score_freeze_sha256'])
    pin(HERE/'selection/calibration_metrics.npz',selection['calibration_metrics_sha256'])
    selected_manifest=read(HERE/'predictions/selected_manifest.json')
    pin(HERE/'selection/selection.json',selected_manifest['selection_sha256'])
    pin(HERE/'predictions/frozen_selected_rankings.npz',selected_manifest['rankings_sha256'])
    join=read(HERE/'evaluation/label_join.json')
    pin(HERE/'predictions/selected_manifest.json',join['predictions_manifest_sha256'])
    result=read(HERE/'RESULTS.json');assert result==read(HERE/'evaluation/results.json')
    times=[freeze['utc'],pf['utc'],sf['utc'],selection['utc'],selected_manifest['utc'],join['utc'],result['utc']]
    assert times==sorted(times);REPORT['time_order_verified']=True
    pools=read(HERE/'inputs/candidate_pools.json');data=load(HERE/'inputs/spectra.npz')
    features=load(HERE/'predictions/candidate_scores.npz');grid=load(HERE/'predictions/ranking_grid.npz')
    selected=load(HERE/'predictions/frozen_selected_rankings.npz');per=load(HERE/'evaluation/per_query.npz')
    within_saved=load(HERE/'evaluation/within_formula_per_query.npz')
    labels={v['molecule_id']:v for v in read(R10/'upload/labels.json')}
    truths=np.array([next((i for i,item in enumerate(pool['identities']) if item['key']==labels[pool['molecule_id']]['key']),-1) for pool in pools])
    rows=np.array([q for q,pool in enumerate(pools) if labels[pool['molecule_id']]['split']=='confirmation'])
    cal=np.array([q for q,pool in enumerate(pools) if labels[pool['molecule_id']]['split']=='calibration'])
    groups=np.array([labels[pools[q]['molecule_id']]['scaffold'] for q in rows])
    raw_scores(pools,features,data);log('RAW_ALL_COMPONENT_SCORES_PASS')
    calibration=load(HERE/'selection/calibration_metrics.npz')
    offsets=grid['offsets'];all_grid_metrics={}
    for arm in ARMS:
        metric_grid=[]
        for k,alpha in enumerate(ALPHAS):
            metrics=[]
            for q,pool in enumerate(pools):
                lo,hi=offsets[q:q+2];actual=ranking(pool,features[arm][lo:hi],arm,alpha)
                assert np.array_equal(actual,grid[arm][k,lo:hi])
                for i,item in enumerate(pool['identities']):
                    if not item['supported']:assert actual[i]==i
                if arm=='fp_isomer':assert [pool['identities'][i]['formula'] for i in actual]==[p['formula'] for p in pool['identities']]
                metrics.append(rr(actual,truths[q])[0])
            metric_grid.append(np.array(metrics))
        all_grid_metrics[arm]=np.stack(metric_grid)
        same(all_grid_metrics[arm][:,cal],calibration[arm])
    base=calibration['base'];rare_count=read(HERE/'checks/preflight.json')['rare_calibration'];assert rare_count<20
    choices={};winner='base';best_mrr=float(base[:,0].mean());simple=('base','mass','acquisition','scratch','fp_isomer','fp','fp_mass16')
    for arm in ARMS:
        values=all_grid_metrics[arm][:,cal];best=0
        for k,alpha in enumerate(ALPHAS):
            eligible=values[k,:,3].mean()>=base[:,3].mean()-.005 and values[k,:,1].mean()>=base[:,1].mean()-.01
            assert eligible==selection['reports'][arm][k]['eligible']
            if eligible and values[k,:,0].mean()>values[best,:,0].mean()+1e-10:best=k
        if values[best,:,0].mean()-base[:,0].mean()<.002:best=0
        choices[arm]=ALPHAS[best];mrr=values[best,:,0].mean()
        if choices[arm]>0 and (mrr>best_mrr+1e-10 or (abs(mrr-best_mrr)<=1e-10 and simple.index(arm)<simple.index(winner))):
            winner=arm;best_mrr=mrr
    assert choices==selection['weights'] and winner==selection['winner'];REPORT['selection_reproduced']=True
    log('ALL_GRID_AND_SELECTION_PASS')
    # Independently reconstruct the placebo map. It was not selected or deployed.
    buckets=collections.defaultdict(list)
    for q,pool in enumerate(pools):
        query_rows=np.flatnonzero(data['query']==q)
        sig=tuple(sorted(zip(data['adduct'][query_rows].tolist(),data['instrument'][query_rows].tolist())))
        buckets[labels[pool['molecule_id']]['formula'],sig].append(q)
    perm=np.arange(len(pools))
    for bucket in buckets.values():
        order=sorted(bucket,key=lambda q:hashlib.sha256(('R37-control|'+pools[q]['molecule_id']).encode()).hexdigest())
        for j,q in enumerate(order):perm[q]=order[j-1]
    assert np.array_equal(perm,selected['permutation']);assert choices['fp_isomer']==0
    for arm in result['summaries']:
        values=[];ranks=[];within=[]
        for q,pool in enumerate(pools):
            lo,hi=offsets[q:q+2]
            if arm in ('base','permuted_isomer'):actual=np.arange(hi-lo)
            else:
                scoring_arm=arm[5:] if arm.startswith('solo_') else arm
                alpha=1. if arm.startswith('solo_') else choices[arm]
                actual=ranking(pool,features[scoring_arm][lo:hi],scoring_arm,alpha)
            assert np.array_equal(actual,selected[arm][lo:hi])
            v,r=rr(actual,truths[q]);values.append(v);ranks.append(r)
            f=labels[pool['molecule_id']]['formula'];filtered=[i for i in actual if pool['identities'][i]['formula']==f]
            if truths[q]>=0 and truths[q] in filtered:
                pos=filtered.index(truths[q])+1;within.append([1/pos if pos<=25 else 0.,pos==1,pos<=3,pos<=25,1.])
            else:within.append([0.,0.,0.,0.,0.])
        values=np.array(values);within=np.array(within)
        same(values,per[arm]);assert np.array_equal(ranks,per[arm+'_ranks'])
        same(within[rows],within_saved[arm])
        same(values[rows].mean(0),[result['summaries'][arm]['metrics'][m] for m in NAMES])
        same(values.mean(0),[result['summaries'][arm]['all512'][m] for m in NAMES])
    matrix=[];expected_ci=[]
    for arm,comparison in result['vs_baseline'].items():
        for name,column in [('mrr25',0),('top1',1),('recall25',3)]:
            delta=per[arm][rows,column]-per['base'][rows,column]
            same(delta.mean(),comparison['metrics'][name]['delta']);matrix.append(delta);expected_ci.append(comparison['metrics'][name]['ci95'])
        base_r=per['base_ranks'][rows];arm_r=per[arm+'_ranks'][rows]
        assert comparison['corrected_top1']==int(((base_r!=1)&(arm_r==1)).sum())
        assert comparison['damaged_top1']==int(((base_r==1)&(arm_r!=1)).sum())
    for arm,comparison in result['within_formula_diagnostic'].items():
        delta=within_saved[arm][:,0]-within_saved['base'][:,0]
        same(delta.mean(),comparison['delta_mrr25']);matrix.append(delta);expected_ci.append(comparison['ci95'])
    same(ci(np.column_stack(matrix),groups),expected_ci)
    changed=perm[rows]!=rows
    same(ci((per['fp_isomer'][rows,0]-per['permuted_isomer'][rows,0])[changed],groups[changed])[0],result['placebo']['ci95'])
    assert result['status']=='INCREMENT_NOT_ESTABLISHED_PENDING_AUDIT'
    assert not result['learned_increment_established'] and result['winner_delta']['ci95'][0]<0
    REPORT['result_reproduced']=True;REPORT['queries']=512;REPORT['baseline_eval_Top1']=int(per['base'][rows,1].sum())
    # Numerical QA, fixed precision before calculation here; NO alpha search.
    # Exact rank ties in mass can be split by sub-instrument floating error.
    numerical_groups=0;affected_queries=set();max_spread=0.;rounded_metrics=[];rounded_orders_changed=0
    for q,pool in enumerate(pools):
        lo,hi=offsets[q:q+2];scores=features['mass'][lo:hi];byformula=collections.defaultdict(list)
        for i,item in enumerate(pool['identities']):
            if item['supported']:byformula[item['formula']].append(i)
        for slots in byformula.values():
            spread=float(np.ptp(scores[slots]))
            if 0<spread<1e-6:
                numerical_groups+=1;affected_queries.add(q);max_spread=max(max_spread,spread)
        actual=ranking(pool,np.round(scores,6),'mass',choices['mass'])
        rounded_orders_changed+=int(not np.array_equal(actual,selected['mass'][lo:hi]))
        rounded_metrics.append(rr(actual,truths[q])[0])
    rounded_metrics=np.array(rounded_metrics)
    REPORT['mass_numerical_tie_diagnostic']=dict(posthoc_only=True,alpha_not_refit=choices['mass'],
        groups_with_nonzero_mass_spread_below_1e_minus6_ppm=numerical_groups,queries_with_such_groups=len(affected_queries),
        max_such_spread_ppm=max_spread,queries_with_changed_order_after_rounding_ppm_6_decimals=rounded_orders_changed,
        rounded_mass_eval_mrr=float(rounded_metrics[rows,0].mean()),original_mass_eval_mrr=float(per['mass'][rows,0].mean()),
        rounded_mass_eval_top1=int(rounded_metrics[rows,1].sum()),original_mass_eval_top1=int(per['mass'][rows,1].sum()),
        no_new_selection_or_adoption=True,
        interpretation='Mass-only RRF exact ties are numerically fragile. Neural weights were all zero; null neural conclusion is unchanged. Fix precision before a future mass-control protocol.')
    REPORT.update(status='PASS_ARITHMETIC_WITH_MASS_TIE_LIMIT',seconds=time.monotonic()-START,
        utc=datetime.now(timezone.utc).isoformat(),code_sha256=sha(__file__),primary_results_unchanged=True,
        reserves_access=False,no_training=True)
    pin(HERE/'RESULTS.json',state['results_sha256'])

if __name__=='__main__':
    destination=HERE/'checks/review.json';assert not destination.exists()
    try:main()
    except Exception as exc:
        REPORT.update(status='FAILED',error=repr(exc));raise
    finally:
        destination.write_text(json.dumps(REPORT,indent=2,allow_nan=False),encoding='utf8')
        print(json.dumps(REPORT),flush=True)
