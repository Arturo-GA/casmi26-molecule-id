import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from r38_common import *
import numpy as np,pandas as pd,pyarrow as pa
pa.set_cpu_count(1);pa.set_io_thread_count(1)

def metrics(scores,index):
    if index<0:return np.zeros(4)
    value=scores[index];before=int((scores>value+1e-6).sum());ties=int((abs(scores-value)<=1e-6).sum())
    ranks=np.arange(before+1,before+ties+1,dtype=float)
    return np.array([np.where(ranks<=25,1/ranks,0).mean(),(ranks<=1).mean(),(ranks<=3).mean(),(ranks<=25).mean()])

def summary(v):return dict(n=len(v),**{name:float(v[:,i].mean()) if len(v) else None for i,name in enumerate(METRICS)})
def intervals(delta,groups):
    if delta.ndim==1:delta=delta[:,None]
    u,inv,counts=np.unique(groups,return_inverse=True,return_counts=True);sums=np.zeros((len(u),delta.shape[1]));np.add.at(sums,inv,delta)
    rng=np.random.default_rng(38038);samples=[]
    for _ in range(50):
        ix=rng.integers(len(u),size=(100,len(u)));samples.append(sums[ix].sum(1)/counts[ix].sum(1)[:,None])
    return np.quantile(np.concatenate(samples),[.025,.975],axis=0).T

def main():
    start=time.monotonic();assert not (HERE/'RESULTS.json').exists()
    prediction=read(HERE/'prediction_freeze.json')
    for name,digest in prediction['files'].items():assert sha(HERE/'predictions'/name)==digest
    save(HERE/'evaluation/label_join.json',dict(utc=utc(),prediction_freeze_sha256=sha(HERE/'prediction_freeze.json')))
    variants=[(a,m) for a in ARMS for m in MODES];names=[a+'__'+m for a,m in variants]
    logits=[np.load(logits_path(a,m),mmap_mode='r') for a,m in variants]
    public_fp=np.load(R35/'catalogue/fingerprints.npy',mmap_mode='r');own_fp=np.load(R32/'data/fingerprints_train.npy',mmap_mode='r')
    feature=load_npz(R36/'features/development.npz');keys=read(R35/'ranking/identity_keys.json');keymap={k:i for i,k in enumerate(keys)}
    roster=pd.read_parquet(HERE/'inputs/roster.parquet');targets=[keymap[k] for k in roster.key]
    closed=read(R34/'inputs/development_pools.json');ids=np.load(R34/'inputs/development_ids.npy');eligible=np.array(list(map(len,closed)))>=2
    assert eligible.sum()==3556
    primary=np.zeros((12,4096,4));conditional=np.zeros_like(primary)
    open_ids=[];open_scores=[];open_offsets=[0];closed_scores=[];closed_offsets=[0]
    for q in range(4096):
        lo,hi=feature['offsets'][q:q+2];reps=feature['rep_ids'][lo:hi];candidates=feature['keys'][lo:hi]
        matrix=np.stack([np.asarray(l[q],float) for l in logits],axis=1)
        scores=np.unpackbits(public_fp[reps],axis=1).astype(float)@matrix
        unique,inv=np.unique(candidates,return_inverse=True);grouped=np.full((len(unique),12),-np.inf);np.maximum.at(grouped,inv,scores)
        hit=np.flatnonzero(unique==targets[q]);true=int(hit[0]) if len(hit) else -1
        for j in range(12):primary[j,q]=metrics(grouped[:,j],true)
        open_ids.append(unique);open_scores.append(grouped);open_offsets.append(open_offsets[-1]+len(unique))
        pool=closed[q];c=np.unpackbits(own_fp[pool],axis=1).astype(float)@matrix;true=pool.index(int(ids[q]))
        for j in range(12):conditional[j,q]=metrics(c[:,j],true)
        closed_scores.append(c);closed_offsets.append(closed_offsets[-1]+len(pool))
        if (q+1)%512==0:log('METRICS_PROGRESS',queries=q+1,seconds=time.monotonic()-start)
    for j,(arm,mode) in enumerate(variants):
        if mode=='original':
            old=load_npz(R35/f'results/development_union_20_{arm}_per_query.npz')['metrics']
            np.testing.assert_allclose(primary[j],old[:,:4],rtol=0,atol=1e-12)
            old=load_npz(R34/f'evaluation/development/best_internal_{arm}_per_identity.npz')['ranked']
            np.testing.assert_allclose(conditional[j,:,:3],old[:,:3],rtol=0,atol=1e-12)
    np.savez_compressed(HERE/'evaluation/open_scores.npz',ids=np.concatenate(open_ids),scores=np.concatenate(open_scores),offsets=np.array(open_offsets))
    np.savez_compressed(HERE/'evaluation/closed_scores.npz',scores=np.concatenate(closed_scores),offsets=np.array(closed_offsets))
    np.savez_compressed(HERE/'evaluation/per_query.npz',primary=primary,conditional=conditional,eligible=eligible)
    groups=roster.scaffold_group.to_numpy();rare=roster.rare.to_numpy(bool);ce=np.load(HERE/'inputs/ce_known.npy');ins=np.load(HERE/'inputs/instrument_known.npy')
    reports={};signals=[]
    for j,(arm,mode) in enumerate(variants):
        original=variants.index((arm,'original'));p=primary[j]-primary[original];c=conditional[j]-conditional[original]
        pci=intervals(p,groups);cci=intervals(c[eligible],groups[eligible])
        material=(p[:,0].mean()<=-.02 and pci[0,1]<0) or (c[eligible,0].mean()<=-.02 and cci[0,1]<0)
        if arm=='pretrained' and mode!='original' and material:signals.append(mode)
        reports[names[j]]=dict(primary=summary(primary[j]),conditional=summary(conditional[j,eligible]),
            delta_primary={name:dict(delta=float(p[:,k].mean()),ci95=pci[k].tolist()) for k,name in enumerate(METRICS)},
            delta_conditional={name:dict(delta=float(c[eligible,k].mean()),ci95=cci[k].tolist()) for k,name in enumerate(METRICS)},
            rare_primary=summary(primary[j,rare]),original_CE_known_primary=summary(primary[j,ce]),
            original_CE_unknown_primary=summary(primary[j,~ce]),instrument_known_queries=int(ins.sum()),material_sensitivity=bool(material))
    next_branch='CONDITION_DROPOUT_PAIRED_PILOT' if signals else 'FIT_DIVERSITY_PAIRED_PILOT'
    result=dict(status='COMPLETE_PENDING_AUDIT',utc=utc(),seconds=time.monotonic()-start,variants=names,
        queries=4096,conditional_queries=int(eligible.sum()),original_R34_R35_reproduced=True,reports=reports,
        material_pretrained_modes=signals,next_R39_branch=next_branch,
        observed_development=True,not_Kaggle_score=True,not_Orbitrap_simulation=True,model_updates=False,
        confirmation_access=False,files={p.name:sha(p) for p in (HERE/'evaluation').glob('*.npz')})
    save(HERE/'RESULTS.json',result);state('COMPLETE_PENDING_AUDIT',active_process=False,completed_utc=utc(),results_sha256=sha(HERE/'RESULTS.json'))
    log('R38_COMPLETE_PENDING_AUDIT',branch=next_branch,signals=signals)

if __name__=='__main__':main()
