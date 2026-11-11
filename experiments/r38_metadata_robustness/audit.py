"""Post-run recalculation, separate from the frozen evaluator; no model selection."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from r38_common import *
import numpy as np

def rank_metrics(scores,truth):
    if truth is None:return np.zeros(4)
    s=scores[truth];higher=np.count_nonzero(scores>s+1e-6);tie=np.count_nonzero(np.abs(scores-s)<=1e-6)
    positions=np.arange(1,tie+1)+higher
    return np.array([sum(1/p for p in positions if p<=25)/tie,
                     np.count_nonzero(positions==1)/tie,np.count_nonzero(positions<=3)/tie,
                     np.count_nonzero(positions<=25)/tie])

def cpu():
    import pandas as pd,pyarrow as pa
    pa.set_cpu_count(1);pa.set_io_thread_count(1)
    started=time.monotonic();result=read(HERE/'RESULTS.json');freeze=read(HERE/'RUN_FREEZE.json')
    for p,h in freeze['files'].items():assert sha(ROOT/p)==h,p
    pf=read(HERE/'prediction_freeze.json')
    for name,h in pf['files'].items():assert sha(HERE/'predictions'/name)==h,name
    for name,h in result['files'].items():assert sha(HERE/'evaluation'/name)==h,name
    assert read(HERE/'evaluation/label_join.json')['utc']>pf['utc']
    roster=pd.read_parquet(HERE/'inputs/roster.parquet');keymap={k:i for i,k in enumerate(read(R35/'ranking/identity_keys.json'))}
    primary=load_npz(HERE/'evaluation/open_scores.npz');closed=load_npz(HERE/'evaluation/closed_scores.npz')
    per=load_npz(HERE/'evaluation/per_query.npz');pools=read(R34/'inputs/development_pools.json');ids=np.load(R34/'inputs/development_ids.npy')
    variants=[(a,m) for a in ARMS for m in MODES]
    recalculated=np.zeros_like(per['primary']);reclosed=np.zeros_like(per['conditional'])
    for q,key in enumerate(roster.key):
        lo,hi=primary['offsets'][q:q+2];hit=np.flatnonzero(primary['ids'][lo:hi]==keymap[key]);truth=int(hit[0]) if len(hit) else None
        cl,ch=closed['offsets'][q:q+2];ci=pools[q].index(int(ids[q]))
        for v in range(12):
            recalculated[v,q]=rank_metrics(primary['scores'][lo:hi,v],truth)
            reclosed[v,q]=rank_metrics(closed['scores'][cl:ch,v],ci)
    np.testing.assert_allclose(recalculated,per['primary'],rtol=0,atol=1e-12)
    np.testing.assert_allclose(reclosed,per['conditional'],rtol=0,atol=1e-12)
    features=load_npz(R36/'features/development.npz');fp=np.load(R35/'catalogue/fingerprints.npy',mmap_mode='r')
    own=np.load(R32/'data/fingerprints_train.npy',mmap_mode='r');logits=[np.load(logits_path(a,m),mmap_mode='r') for a,m in variants]
    ix=sorted(range(4096),key=lambda i:hashlib.sha256(('R38-audit|'+str(i)).encode()).hexdigest())[:48]
    max_score_error=0.;checked_scores=0
    for q in ix:
        lo,hi=features['offsets'][q:q+2];ol,oh=primary['offsets'][q:q+2];cl,ch=closed['offsets'][q:q+2]
        bits=np.unpackbits(fp[features['rep_ids'][lo:hi]],axis=1).astype(float);keys=features['keys'][lo:hi]
        cb=np.unpackbits(own[pools[q]],axis=1).astype(float)
        for v in range(12):
            raw=bits@np.asarray(logits[v][q],float)
            expected=np.array([raw[keys==k].max() for k in primary['ids'][ol:oh]])
            actual=primary['scores'][ol:oh,v];err=float(abs(expected-actual).max());max_score_error=max(max_score_error,err)
            np.testing.assert_allclose(actual,expected,rtol=1e-12,atol=1e-8)
            np.testing.assert_allclose(closed['scores'][cl:ch,v],cb@np.asarray(logits[v][q],float),rtol=1e-12,atol=1e-8)
            checked_scores+=len(actual)+len(pools[q])
    unknown_checks={}
    ce=np.load(HERE/'inputs/ce_known.npy');ins=np.load(HERE/'inputs/instrument_known.npy')
    for a in ARMS:
        original=np.load(logits_path(a,'original'),mmap_mode='r')
        for m,mask in [('hide_ce',~ce),('hide_instrument',~ins),('hide_both',~ce&~ins)]:
            current=np.load(logits_path(a,m),mmap_mode='r');assert np.isfinite(current).all()
            error=float(abs(current[mask]-original[mask]).max()) if mask.any() else 0.
            assert error<1e-4,(a,m,error)
            unknown_checks[a+'__'+m]=dict(n=int(mask.sum()),max_logit_error=error)
    selected=[]
    groups=roster.scaffold_group.to_numpy();eligible=per['eligible']
    for v,(a,m) in enumerate(variants):
        ori=variants.index((a,'original'));report=result['reports'][a+'__'+m];material=False
        for domain,mask,label in [('primary',np.ones(4096,bool),'primary'),('conditional',eligible,'conditional')]:
            scores=per[domain][v,mask];base=per[domain][ori,mask];delta=scores-base
            _,inverse,counts=np.unique(groups[mask],return_inverse=True,return_counts=True)
            totals=np.zeros((len(counts),4));np.add.at(totals,inverse,delta)
            rng=np.random.default_rng(38038);draws=[]
            for _ in range(50):
                sample=rng.integers(len(counts),size=(100,len(counts)))
                draws.append(totals[sample].sum(axis=1)/counts[sample].sum(axis=1)[:,None])
            ci=np.quantile(np.concatenate(draws),[.025,.975],axis=0).T
            for k,metric in enumerate(METRICS):
                np.testing.assert_allclose(report[label][metric],scores[:,k].mean(),atol=1e-12)
                np.testing.assert_allclose(report['delta_'+label][metric]['ci95'],ci[k],atol=1e-12)
            material |= bool(delta[:,0].mean()<=-.02 and ci[0,1]<0)
        assert material==report['material_sensitivity']
        if a=='pretrained' and m!='original' and material:selected.append(m)
    assert selected==result['material_pretrained_modes']
    report=dict(status='PASS_CPU_RECALCULATION',utc=utc(),seconds=time.monotonic()-started,
                frozen_files=len(freeze['files']),metrics_recomputed=4096*12*2,scores_checked=checked_scores,
                max_score_error=max_score_error,unknown_input_invariance=unknown_checks,
                material_pretrained_modes=selected,RESULTS_sha256=sha(HERE/'RESULTS.json'),
                audit_script_sha256=sha(__file__),external_independent_reviewer=False)
    save(HERE/'checks/cpu_audit.json',report);log('CPU_AUDIT_PASS',seconds=report['seconds'])

def gpu():
    import infer,torch
    infer.settings();pairs=np.load(R34/'inputs/development_pairs.npy');data=infer.Observed();stats=read(R34/'inputs/target_statistics.json')
    ix=np.array(sorted(range(4096),key=lambda i:hashlib.sha256(('R38-replay|'+str(i)).encode()).hexdigest())[:8])
    checks={}
    with torch.inference_mode():
        b=data.batch(pairs[ix].reshape(-1))
        for a in ARMS:
            net=infer.model(a).cuda()
            for m in MODES:
                value=infer.corrected(net(infer.transform(b,m)),stats).reshape(len(ix),2,-1).mean(1).cpu().numpy()
                stored=np.load(logits_path(a,m),mmap_mode='r')[ix]
                err=float(abs(value-stored).max());assert err<1e-4,(a,m,err)
                checks[a+'__'+m]=err
            del net
    report=dict(status='PASS_GPU_REPLAY',utc=utc(),queries=ix.tolist(),max_errors=checks,
                cpu_threads=torch.get_num_threads(),peak_gpu_gib=torch.cuda.max_memory_allocated()/1024**3,
                script_sha256=sha(__file__))
    save(HERE/'checks/gpu_audit.json',report);log('GPU_AUDIT_PASS',max_error=max(checks.values()))

if __name__=='__main__':
    if '--gpu' in sys.argv:gpu()
    else:cpu()
