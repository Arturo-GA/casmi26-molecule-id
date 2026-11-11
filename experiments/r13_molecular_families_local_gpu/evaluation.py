def rr(r):return np.where(r<=25,1./r,0.)
def rank(scores,truth):
    if truth<0:return 10**9
    return 1+int(np.count_nonzero(np.delete(scores,truth)>=scores[truth]-1e-6))
def rank_positions(scores):return 1+np.searchsorted(np.sort(-scores),-scores,side='left')
def fused(base,aux,weight):
    if weight==0:return base.copy()
    return ((1-weight)/(3+rank_positions(base))+weight/(3+rank_positions(aux))).astype(np.float64)
def fusion_preflight():
    base=np.array([2.,1.,-1.,0.]);aux=np.array([-.5,.5,.2,.2]);order=np.array([2,0,3,1])
    np.testing.assert_array_equal(fused(base,aux,0),base)
    for weight in GRID:
        a=fused(base,aux,weight);np.testing.assert_array_equal(fused(base[order],aux[order],weight),a[order]);assert np.isfinite(a).all()
    assert rank(fused(base,aux,0),0)==1 and rank(base,-1)==10**9
    assert rank(np.ones(4),0)==4
    save('fusion_preflight.json',dict(status='PASS',invariants=['weight_zero_exact_baseline','candidate_order','missing_truth','conservative_ties']))

def calibrate(rows,qids,offsets,r11):
    is_cal=np.array([r['split']=='validation' for r in rows]);ids=np.flatnonzero(is_cal)
    with np.load(ROOT/'r6_multiview_transfer_gpu/upload/arrays.npz') as z:truth=z['truth'][qids[ids]]
    assert len(ids)==1000;grid={a:{str(w):[] for w in GRID} for a in ARMS}
    for seed in SEEDS:
        with np.load(OUT/f'scores_{seed}.npz') as archive:
            z={k:archive[k] for k in archive.files}
            for arm in ARMS:
                for weight in GRID:
                    ranks=[]
                    for j,i in enumerate(ids):
                        lo,hi=offsets[i:i+2];ranks.append(rank(fused(z['base'][lo:hi],z[arm][lo:hi],weight),truth[j]))
                    grid[arm][str(weight)].append(float(rr(np.array(ranks)).mean()))
    weights={a:max(GRID,key=lambda w:(np.mean(grid[a][str(w)]),-w)) for a in ARMS}
    model_hashes={f'model_{a}_{s}.pt':sha(OUT/f'model_{a}_{s}.pt') for a in HEADS for s in SEEDS}
    score_hashes={f'scores_{s}.npz':sha(OUT/f'scores_{s}.npz') for s in SEEDS}
    save('calibration.json',dict(weights=weights,grid=grid,queries=len(ids),criterion='mean three-seed validation MRR25; ties smaller weight',
        model_hashes=model_hashes,score_hashes=score_hashes,frozen_before_evaluation=True,updated_unix=time.time()))
    log('FUSION WEIGHTS FROZEN '+json.dumps(weights))

def evaluate(rows,qids,offsets,r11):
    calibration=read(OUT/'calibration.json');weights=calibration['weights']
    for name,value in calibration['model_hashes'].items():assert sha(OUT/name)==value
    for name,value in calibration['score_hashes'].items():assert sha(OUT/name)==value
    is_cal=np.array([r['split']=='validation' for r in rows]);ids=np.flatnonzero(~is_cal);test_rows=[rows[i] for i in ids]
    with np.load(ROOT/'r6_multiview_transfer_gpu/upload/arrays.npz') as z:truth=z['truth'][qids[ids]]
    names=('baseline',)+ARMS;ranks={a:[] for a in names};fixed={a:[] for a in ARMS};audits=0;confidence=[]
    for seed in SEEDS:
        results={a:[] for a in names};sens={a:[] for a in ARMS};flat={a:[] for a in names}
        with np.load(OUT/f'scores_{seed}.npz') as archive:
            z={k:archive[k] for k in archive.files}
            confidence.append(z['family_confidence'][ids])
            for j,i in enumerate(ids):
                lo,hi=offsets[i:i+2];base=z['base'][lo:hi];t=truth[j]
                for name in names:
                    value=base if name=='baseline' else fused(base,z[name][lo:hi],weights[name])
                    result=rank(value,t);independent=10**9 if t<0 else 1+sum(float(value[k])>=float(value[t]-1e-6) for k in range(len(value)) if k!=t)
                    assert result==independent,(seed,name,int(i));audits+=1;results[name].append(result);flat[name].append(value)
                    if name!='baseline':sens[name].append(rank(fused(base,z[name][lo:hi],.20),t))
                    if name!='baseline' and weights[name]==0:assert result==results['baseline'][-1]
            for name in names:ranks[name].append(np.array(results[name],np.int64))
            for name in ARMS:fixed[name].append(np.array(sens[name],np.int64))
            np.savez_compressed(OUT/f'evaluation_{seed}.npz',qids=qids[ids],offsets=np.r_[0,np.cumsum(np.diff(offsets)[ids])],
                **{a+'_ranks':np.array(v,np.int64) for a,v in results.items()},**{a+'_scores':np.concatenate(v) for a,v in flat.items()})
    ranks={a:np.stack(v) for a,v in ranks.items()};values={a:rr(v) for a,v in ranks.items()};fixed={a:rr(np.stack(v)) for a,v in fixed.items()}
    src=np.array([r['source'] for r in test_rows]);masks=dict(ood=src!='enveda-180',enveda=src=='enveda-180',multiview=np.array([r['n_views']>=2 for r in test_rows]))
    conf=np.mean(confidence,axis=0);masks['low_entropy']=conf>=.75;masks['higher_entropy']=conf<.75
    for s in sorted(set(src)):masks['source_'+s]=src==s
    contrasts=[('families','baseline'),('families','metadata'),('families','fingerprint'),('families','permuted'),('fingerprint','baseline'),('metadata','baseline')]
    panels={}
    for name,mask in masks.items():
        if not mask.any():continue
        subset=[r for r,k in zip(test_rows,mask) if k]
        comparisons={a+'_minus_'+b:r11.paired_interval(values[a][:,mask]-values[b][:,mask],subset) for a,b in contrasts}
        panels[name]=dict(n=int(mask.sum()),arms={a:dict(mrr25=float(v[:,mask].mean()),per_seed=v[:,mask].mean(1).tolist(),
            top1=float((ranks[a][:,mask]==1).mean()),recall25=float((ranks[a][:,mask]<=25).mean()),
            top1_fixed_per_seed=(((ranks[a][:,mask]==1)&(ranks['baseline'][:,mask]!=1)).sum(1)).tolist(),
            top1_lost_per_seed=(((ranks[a][:,mask]!=1)&(ranks['baseline'][:,mask]==1)).sum(1)).tolist()) for a,v in values.items()},
            comparisons=comparisons,fixed_weight_020_sensitivity={a:float(v[:,mask].mean()) for a,v in fixed.items()})
    primary=panels['ood']['comparisons']['families_minus_baseline'];meta=panels['ood']['comparisons']['families_minus_metadata'];finger=panels['ood']['comparisons']['families_minus_fingerprint']
    promising=primary['ci95'][0]>0 and min(primary['per_seed_delta'])>0
    report=dict(status='COMPLETE_AUDITED',experiment='R13-MOLECULAR-FAMILIES',primary=primary,panels=panels,fusion_weights=weights,
        promising_for_new_confirmation=promising,semantic_specific_advantage=promising and meta['ci95'][0]>0 and finger['ci95'][0]>0,
        audit=dict(status='PASS',independently_recomputed_ranks=audits,model_score_hashes_unchanged=True,zero_weight_exact_baseline=True),
        exploratory_reused_panels=True,independent_confirmation=False,public_0479_tested=False,competition_submission=False,
        selection=[read(OUT/f'selection_{h}_{s}.json') for s in SEEDS for h in HEADS],kernel_sha256=sha(__file__),elapsed_seconds=time.monotonic()-START,
        limitations=['Labels computational, not curated','R6 representations frozen; not a test of all family architectures','Entropy is not calibrated correctness','External training excludes heldout formula/scaffold; support is narrower than full chemical universe'])
    save('metrics.json',report);save('evaluation_rows.json',test_rows);log('R13 COMPLETE '+json.dumps(dict(primary=primary,promising=promising,semantic_specific=report['semantic_specific_advantage'])))
