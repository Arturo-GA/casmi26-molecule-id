import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from r44_common import *
import pandas as pd,pyarrow as pa
pa.set_cpu_count(1);pa.set_io_thread_count(1)
NAMES=('original_two','mean_all','random_view','oracle_original','oracle_all')
METRICS=('mrr25','top1','top3','recall25')
def metric(s,i):
    if i<0:return np.zeros(4)
    before=np.count_nonzero(s>s[i]+1e-6);nt=np.count_nonzero(abs(s-s[i])<=1e-6);r=np.arange(before+1,before+nt+1,dtype=float)
    return np.array([np.where(r<=25,1/r,0).mean(),(r==1).mean(),(r<=3).mean(),(r<=25).mean()])
def summary(v):return dict(n=len(v),**{k:float(v[:,j].mean()) if len(v) else None for j,k in enumerate(METRICS)})
def contrast(v,b,groups):
    if len(v)<2:return {k:dict(delta=None,ci95=[None,None]) for k in METRICS}
    diff=v-b;_,inv,counts=np.unique(groups,return_inverse=True,return_counts=True);sums=np.zeros((len(counts),4));np.add.at(sums,inv,diff)
    rng=np.random.default_rng(44044);draws=[]
    for _ in range(50):
        ids=rng.integers(len(counts),size=(100,len(counts)));draws.append(sums[ids].sum(1)/counts[ids].sum(1)[:,None])
    ci=np.quantile(np.concatenate(draws),[.025,.975],axis=0).T
    return {k:dict(delta=float(diff[:,j].mean()),ci95=ci[j].tolist()) for j,k in enumerate(METRICS)}
def main():
    assert not (HERE/'RESULTS.json').exists();start=time.monotonic();state('EVALUATING',active_process=True,pid=os.getpid())
    prediction=read(HERE/'prediction_freeze.json')
    for name,h in prediction['files'].items():assert sha(HERE/'predictions'/name)==h
    inputs=[Path(__file__),HERE/'r44_common.py',HERE/'PROTOCOL.txt',R32/'data/training_identities.parquet',R35/'ranking/identity_keys.json',R36/'selection/selection.json']
    save(HERE/'EVALUATION_FREEZE.json',dict(utc=utc(),prediction_freeze_sha256=sha(HERE/'prediction_freeze.json'),files={p.relative_to(ROOT).as_posix():sha(p) for p in inputs}))
    view=loadz(HERE/'inputs/views.npz');f=loadz(R36/'features/internal.npz');packed=np.load(R35/'catalogue/fingerprints.npy',mmap_mode='r');logits=np.load(HERE/'predictions/spectral_logits.npy',mmap_mode='r')
    meta=pd.read_parquet(R32/'data/training_identities.parquet').iloc[view['identity_indices']].reset_index(drop=True);lookup={k:i for i,k in enumerate(read(R35/'ranking/identity_keys.json'))}
    metrics=np.zeros((len(NAMES),len(meta),4));individual=[];bestold=[];bestall=[];scorearrays=[];keyarrays=[];offsets=[0]
    for j,q in enumerate(view['query_indices']):
        lo,hi=f['offsets'][q:q+2];vl,vh=view['offsets'][j:j+2];nold=int(view['original_count'][j]);nv=int(vh-vl)
        x=np.unpackbits(packed[f['rep_ids'][lo:hi]],axis=1).astype(float);single=x@np.asarray(logits[vl:vh],float).T
        base=f['fp'][lo:hi];expanded=(base*nold+single[:,nold:].sum(1))/nv if nv>nold else base.copy()
        penalty=16*f['scale'][q]*f['penalties'][lo:hi,3];raw=np.c_[base,expanded,single]-penalty[:,None]
        keys,iv=np.unique(f['keys'][lo:hi],return_inverse=True);scores=np.full((len(keys),2+nv),-np.inf);np.maximum.at(scores,iv,raw)
        hit=np.flatnonzero(keys==lookup[meta.iloc[j].key]);at=int(hit[0]) if len(hit) else -1
        v=np.stack([metric(scores[:,c],at) for c in range(2+nv)])
        old=max(range(nold),key=lambda k:tuple(v[2+k])+(-k,));all_=max(range(nv),key=lambda k:tuple(v[2+k])+(-k,))
        metrics[:,j]=np.stack([v[0],v[1],v[2:].mean(0),v[2+old],v[2+all_]])
        individual.append(v[2:]);bestold.append(old);bestall.append(all_);scorearrays.append(scores[:,:2]);keyarrays.append(keys);offsets.append(offsets[-1]+len(keys))
        if nv==nold:np.testing.assert_array_equal(scores[:,0],scores[:,1])
    np.savez_compressed(HERE/'evaluation/metrics.npz',metrics=metrics,individual=np.concatenate(individual),best_original=np.array(bestold),best_all=np.array(bestall))
    np.savez_compressed(HERE/'evaluation/scores.npz',scores=np.concatenate(scorearrays),keys=np.concatenate(keyarrays),offsets=np.array(offsets))
    ref=read(ROOT/'experiments/r43_fingerprint_readout/selection.json')['reports_A']['loglikelihood_mass']['metrics']
    for i,m in enumerate(METRICS):assert abs(metrics[0,:,i].mean()-ref[m])<1e-12
    extra=np.diff(view['offsets'])-view['original_count'];target=view['tims']&(extra>0);multi=extra>0;groups=meta.scaffold_group.to_numpy()
    reports={a:dict(all=summary(metrics[i]),targetlike_extra=summary(metrics[i,target]),extra=summary(metrics[i,multi])) for i,a in enumerate(NAMES)}
    comparisons=dict(mean_all=contrast(metrics[1],metrics[0],groups),targetlike_extra=contrast(metrics[1,target],metrics[0,target],groups[target]),
        oracle_added_views=contrast(metrics[4,multi],metrics[3,multi],groups[multi]))
    t=comparisons['targetlike_extra']['mrr25'];g=comparisons['mean_all']['mrr25'];o=comparisons['oracle_added_views']['mrr25']
    real=t['delta'] is not None and t['delta']>=.005 and t['ci95'][0]>0 and g['delta']>=-.005
    opportunity=int(multi.sum())>=500 and o['delta'] is not None and o['delta']>=.02
    result=dict(status='REAL_MULTIVIEW_DEVELOPMENT_SIGNAL' if real else 'ORACLE_OPPORTUNITY_ONLY' if opportunity else 'MULTIVIEW_OPPORTUNITY_NOT_ESTABLISHED',utc=utc(),seconds=time.monotonic()-start,
      real_average_gate=bool(real),oracle_opportunity_gate=bool(opportunity),reports=reports,contrasts=comparisons,primary_target_queries=int(target.sum()),
      added_views_queries=int(multi.sum()),baseline_replayed=True,observed_A_only=True,sealed_read=False,oracle_is_not_a_predictor=True,
      next_action='TEST_LOCKED_MEAN_POLICY_ON_B' if real else 'TRAIN_ONE_PAIRED_MULTIVIEW_PILOT' if opportunity else 'CHANGE_HYPOTHESIS_NO_LARGE_CACHE')
    save(HERE/'RESULTS.json',result);state('COMPLETE_PENDING_AUDIT',active_process=False,pid=None,scientific_status=result['status']);log('PILOT_COMPLETE',status=result['status'],primary=t,oracle=o)
if __name__=='__main__':main()
