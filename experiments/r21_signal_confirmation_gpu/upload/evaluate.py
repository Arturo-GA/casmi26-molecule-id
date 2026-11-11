"""Calibration then one-time confirmation; ranking is completed before test labels open."""
import hashlib,json,sys
from pathlib import Path
import numpy as np
import pandas as pd
from metric_key import metric_key
ARMS=('r6','coverage','differential','scrambled');GRID=(0.,.05,.10,.20,.35,.50)

def fuse(candidates,scores,supported,w,protected=False):
    if protected or w==0 or sum(supported)<2:return list(candidates)
    positions=np.flatnonzero(supported);v=np.asarray(scores)[positions]
    order=np.argsort(-v,kind='stable');rr=np.empty(len(order),int);rr[order]=np.arange(1,len(order)+1)
    fused=(1-w)/(3+positions+1)+w/(3+rr)
    perm=np.argsort(-fused,kind='stable');result=list(candidates)
    for slot,j in zip(positions,positions[perm]):result[slot]=candidates[j]
    assert sorted(result)==sorted(candidates)
    assert all(result[i]==candidates[i] for i,yes in enumerate(supported) if not yes)
    return result

def rr(keys,target):
    return next((1./(i+1) for i,k in enumerate(keys[:25]) if k==target),0.)

def ci(delta,groups):
    unique,ix=np.unique(groups,return_inverse=True);counts=np.bincount(ix);sums=np.bincount(ix,weights=delta)
    rng=np.random.default_rng(10101);values=[]
    for start in range(0,5000,100):
        sampled=rng.integers(0,len(unique),(min(100,5000-start),len(unique)))
        values.extend((sums[sampled].sum(1)/counts[sampled].sum(1)).tolist())
    return dict(delta=float(np.mean(delta)),ci95=np.quantile(values,[.025,.975]).tolist(),clusters=len(unique),queries=len(delta))

def main():
    payload=Path(sys.argv[1]);work=Path(sys.argv[2]);features=work/'r10_features'
    frame=pd.read_csv(work/'r10_baseline_0479.csv',dtype=str,keep_default_na=False);ids=frame.molecule_id.tolist();base_lists=[s.split(';') for s in frame.smiles]
    pools=json.loads((features/'candidate_pools.json').read_text());molecules=json.loads((features/'molecules.json').read_text())
    with np.load(work/'r10_frozen_predictions.npz') as z:a={k:z[k] for k in z.files}
    nf=pd.read_parquet(work/'neural_candidate_features.parquet',columns=['molecule_id','library_max'])
    library=nf.groupby('molecule_id').library_max.max().to_dict()
    rankings={arm:{w:[] for w in GRID} for arm in ARMS};seed_rankings={seed:[] for seed in range(3)};key_cache={}
    def keys(smis):
        for s in smis:
            if s not in key_cache:key_cache[s]=metric_key(s)
        return [key_cache[s] for s in smis]
    base_keys=[keys(c) for c in base_lists]
    seed_scores=[];supports=[];protected=[]
    for i,(mid,candidates) in enumerate(zip(ids,base_lists)):
        lookup={s:j for j,s in enumerate(pools[mid])};ix=a['offsets'][i]+np.array([lookup[s] for s in candidates]);mid_ix=a['cids'][ix]
        support=a['supported'][mid_ix];protect=library.get(mid,0.)>=.90 or not a['query_supported'][i]
        supports.append(support);protected.append(protect)
        research={'r6':a['base'][:,ix].mean(0)}
        for ai,arm in enumerate(ARMS[1:]):research[arm]=(a['base'][:,ix]+a['residual'][ai][:,ix]).mean(0)
        seed_scores.append(a['base'][:,ix]+a['residual'][1][:,ix])
        for arm in ARMS:
            for w in GRID:rankings[arm][w].append(keys(fuse(candidates,research[arm],support,w,protect)))
    # Persist label-free predictions before calibration and test scoring.
    raw=dict(ids=ids,baseline=base_keys,rankings={arm:{str(w):v for w,v in values.items()} for arm,values in rankings.items()},protected=protected)
    (work/'r10_ranked_predictions.json').write_text(json.dumps(raw,separators=(',',':')))
    calibration=json.loads((payload/'calibration_labels.json').read_text());cal_map={r['molecule_id']:r for r in calibration};cal_ix=[i for i,mid in enumerate(ids) if mid in cal_map]
    assert len(cal_ix)>=64
    selected={};cal_metrics={}
    for arm in ARMS:
        scores=[float(np.mean([rr(rankings[arm][w][i],cal_map[ids[i]]['key']) for i in cal_ix])) for w in GRID]
        selected[arm]=GRID[int(np.argmax(scores))];cal_metrics[arm]=dict(zip(map(str,GRID),scores))
    selection=dict(weights=selected,grid=list(GRID),calibration_mrr=cal_metrics,calibration_queries=len(cal_ix),ties='smallest weight',test_labels_opened=False,predictions_sha256=hashlib.sha256((work/'r10_ranked_predictions.json').read_bytes()).hexdigest())
    freeze=work/'r10_frozen_selection.json';assert not freeze.exists();freeze.write_text(json.dumps(selection,indent=2));selection_hash=hashlib.sha256(freeze.read_bytes()).hexdigest()
    print('R10 CALIBRATION FROZEN',json.dumps(selected),flush=True)
    test=json.loads((payload/'confirmation_labels.json').read_text());test_map={r['molecule_id']:r for r in test};ix=[i for i,mid in enumerate(ids) if mid in test_map]
    assert len(ix)>=128 and not set(test_map)&set(cal_map)
    assert not {r['scaffold'] for r in test}&{r['scaffold'] for r in calibration}
    truth=[test_map[ids[i]]['key'] for i in ix];groups=[test_map[ids[i]]['scaffold'] for i in ix];formulas=[test_map[ids[i]]['formula'] for i in ix]
    scores={'baseline':np.array([rr(base_keys[i],t) for i,t in zip(ix,truth)])};metrics={}
    for arm in ARMS:scores[arm]=np.array([rr(rankings[arm][selected[arm]][i],t) for i,t in zip(ix,truth)])
    for arm,v in scores.items():
        metrics[arm]=dict(mrr25=float(v.mean()),top1=float((v==1).mean()),recall25=float((v>0).mean()),queries=len(v))
        assert np.array_equal(v>0,scores['baseline']>0),'Reranker altered candidate coverage'
    contrasts={}
    for other in ('baseline','coverage','scrambled','r6'):
        delta=scores['differential']-scores[other];contrasts['differential_minus_'+other]=dict(scaffold=ci(delta,groups),formula=ci(delta,formulas),improved=int((delta>0).sum()),worsened=int((delta<0).sum()))
    seed_deltas=[]
    for seed in range(3):
        vals=[]
        for i,t in zip(ix,truth):vals.append(rr(keys(fuse(base_lists[i],seed_scores[i][seed],supports[i],selected['differential'],protected[i])),t))
        seed_deltas.append(float(np.mean(vals)-scores['baseline'].mean()))
    slices={}
    for name,mask in (
        ('new_r8_scaffold',[test_map[ids[i]]['new_r8_scaffold'] for i in ix]),
        ('new_r8_formula',[test_map[ids[i]]['new_r8_formula'] for i in ix]),
        ('precursor_within10ppm',[abs(test_map[ids[i]]['precursor_error_ppm'])<=10 for i in ix]),
        ('retrieved',[v>0 for v in scores['baseline']]),('library_protected',[protected[i] for i in ix])):
        mask=np.array(mask,bool)
        slices[name]=dict(queries=int(mask.sum()),mrr={arm:float(v[mask].mean()) if mask.any() else None for arm,v in scores.items()})
    sensitivity={arm:float(np.mean([rr(rankings[arm][.20][i],t) for i,t in zip(ix,truth)])) for arm in ARMS}
    integrity=json.loads((work/'r10_baseline_integrity.json').read_text())
    passed=integrity['status']=='PASS' and contrasts['differential_minus_baseline']['scaffold']['ci95'][0]>0 and contrasts['differential_minus_coverage']['scaffold']['ci95'][0]>0 and min(seed_deltas)>=0
    result=dict(status='CONFIRMATION_PASS' if passed else 'CONFIRMATION_NOT_ESTABLISHED',metrics=metrics,contrasts=contrasts,seed_deltas=seed_deltas,slices=slices,fixed_weight_020_sensitivity=sensitivity,
        weights=selected,selection_sha256=selection_hash,baseline_integrity=integrity['status'],claimed_public_baseline_lb=.479,not_a_leaderboard_score=True,
        limitations=json.loads((payload/'panel_manifest.json').read_text())['limitations'])
    (work/'r10_metrics.json').write_text(json.dumps(result,indent=2,allow_nan=False));assert hashlib.sha256(freeze.read_bytes()).hexdigest()==selection_hash
    per=[]
    for pos,i in enumerate(ix):per.append(dict(molecule_id=ids[i],key=truth[pos],scaffold=groups[pos],formula=formulas[pos],**{arm:float(v[pos]) for arm,v in scores.items()}))
    (work/'r10_per_query.json').write_text(json.dumps(per,indent=2))
    print('R10 RESULT',json.dumps(result),flush=True)

if __name__=='__main__':main()
