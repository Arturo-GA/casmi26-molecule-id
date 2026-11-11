from common import *
import numpy as np,pandas as pd,pyarrow as pa
pa.set_cpu_count(1);pa.set_io_thread_count(1)

def rank_metrics(ids,scores,target):
    hit=np.flatnonzero(ids==target);values=np.zeros(7,float)
    if not len(hit):return values,0
    assert len(hit)==1
    at=int(hit[0]);truth=scores[at];before=int(np.sum(scores>truth+1e-6));ties=int(np.sum(abs(scores-truth)<=1e-6))
    rr=np.arange(before+1,before+ties+1,dtype=float)
    values[:6]=[np.where(rr<=25,1/rr,0).mean(),(rr<=1).mean(),(rr<=3).mean(),(rr<=25).mean(),(rr<=100).mean(),(rr<=1000).mean()]
    ordered=np.lexsort((ids,-scores));op=int(np.flatnonzero(ids[ordered]==target)[0])+1;values[6]=op==1
    return values,op

def group_max(keys,values):
    unique,inv=np.unique(keys,return_inverse=True);out=np.full(len(unique),-np.inf)
    np.maximum.at(out,inv,values);return unique,out

def huber(residual):
    a=np.abs(residual);return np.where(a<=1,.5*a*a,a-.5)

def composition(predicted,candidate_counts,stats):
    mu=np.asarray(stats['property_mean'][:12],float);sd=np.asarray(stats['property_std'][:12],float)
    active=np.asarray(stats['property_active'][:12],bool)&(np.asarray(stats['property_positive_count'][:12])>=100)
    target=(np.log1p(np.asarray(candidate_counts,float))-mu)/sd
    physical=np.maximum(np.asarray(predicted[:12],float),-mu/sd)
    return huber(target[:,active]-physical[None,active]).mean(1)

def summarize(v,mask=None):
    if mask is not None:v=v[mask]
    return dict(n=len(v),**{m:float(v[:,i].mean()) if len(v) else None for i,m in enumerate(METRICS)})

def bootstrap(delta,groups):
    delta=np.asarray(delta,float)
    if delta.ndim==1:delta=delta[:,None]
    u,inv,counts=np.unique(groups,return_inverse=True,return_counts=True)
    if len(u)<2:return [[None,None] for _ in range(delta.shape[1])]
    sums=np.zeros((len(u),delta.shape[1]));np.add.at(sums,inv,delta)
    rng=np.random.default_rng(SEED);draws=[]
    for lo in range(0,5000,100):
        indexes=rng.integers(len(u),size=(min(100,5000-lo),len(u)))
        draws.append(sums[indexes].sum(1)/counts[indexes].sum(1)[:,None])
    return np.quantile(np.concatenate(draws),[.025,.975],axis=0).T.tolist()

def load_features(panel):
    with np.load(HERE/f'features/{panel}.npz',allow_pickle=False) as z:return {k:z[k] for k in z.files}

def query_scores(features,q,arm,weight):
    if weight==0:
        lo,hi=features['base_offsets'][q:q+2]
        return features['base_ids'][lo:hi],features['base_scores'][lo:hi]
    lo,hi=features['offsets'][q:q+2];pidx=4 if arm=='permuted_counts' else ARMS.index(arm) if arm!='baseline' else 0
    values=features['fp'][lo:hi]-weight*features['scale'][q]*features['penalties'][lo:hi,pidx]
    return group_max(features['keys'][lo:hi],values)

def make_permutation(panel,observed):
    pairs=np.load(R34/f'inputs/{panel}_pairs.npy');instrument=np.load(R32/'data/instrument.npy',mmap_mode='r')[pairs]
    groups={};n=len(pairs)
    for q in range(n):
        sig=tuple(sorted(zip(observed['adduct'][q].tolist(),instrument[q].tolist())))
        bucket=(int(np.floor(np.median(observed['neutral'][q])/2)),sig)
        groups.setdefault(bucket,[]).append(q)
    perm=np.arange(n)
    for values in groups.values():
        if len(values)<2:continue
        ordered=sorted(values,key=lambda q:hashlib.sha256(f'R36-permute|{panel}|{q}'.encode()).hexdigest())
        perm[ordered]=np.roll(ordered,1)
    assert np.array_equal(np.sort(perm),np.arange(n))
    return perm

def make_features(panel):
    start=time.monotonic();disk();out=HERE/'features';out.mkdir(exist_ok=True)
    assert not (out/f'{panel}.json').exists(),'Do not repeat completed features'
    table=pd.read_parquet(R35/'catalogue/representations.parquet',columns=['key','mass'])
    identity_keys=read(R35/'ranking/identity_keys.json');mapping={k:i for i,k in enumerate(identity_keys)}
    gids=np.array([mapping[k] for k in table.key],np.int32);mass=table.mass.to_numpy(np.float64);order=np.argsort(mass,kind='stable');ordered_mass=mass[order]
    fp=np.load(R35/'catalogue/fingerprints.npy',mmap_mode='r');counts=np.load(HERE/'inputs/atom_counts.npy',mmap_mode='r')
    with np.load(R35/f'inputs/{panel}_observed.npz') as f:observed={k:f[k] for k in f.files}
    perm=make_permutation(panel,observed)
    properties={a:np.load(prediction_path(panel,a),mmap_mode='r') for a in ('pretrained','acquisition','scratch')}
    logits=np.load(prediction_path(panel,'pretrained','logits'),mmap_mode='r')
    stats=read(R34/'inputs/target_statistics.json')
    with np.load(R35/f'ranking/{panel}_union_20_pretrained.npz') as z:base={k:z[k] for k in ['ids','scores','offsets']}
    arrays={k:[] for k in ['rep_ids','keys','fp','penalties']};offsets=[0];scales=[];max_error=0.
    for q in range(len(logits)):
        parts=[]
        for neutral,pre in zip(observed['neutral'][q],observed['precursor'][q]):
            tol=pre*20e-6;lo=np.searchsorted(ordered_mass,neutral-tol,'left');hi=np.searchsorted(ordered_mass,neutral+tol,'right');parts.append(order[lo:hi])
        ix=np.unique(np.concatenate(parts));bits=np.unpackbits(np.asarray(fp[ix]),axis=1).astype(np.float64)
        raw=bits@np.asarray(logits[q],float);group_ids,base_scores=group_max(gids[ix],raw)
        lo,hi=base['offsets'][q:q+2];bids=base['ids'][lo:hi];bscores=base['scores'][lo:hi];bo=np.argsort(bids)
        assert np.array_equal(group_ids,bids[bo]),'R35 pool mismatch'
        error=float(np.max(abs(base_scores-bscores[bo]))) if len(base_scores) else 0.
        assert error<1e-8,('Baseline score mismatch',q,error);max_error=max(max_error,error)
        scale=max(1.,float(np.quantile(bscores,.75)-np.quantile(bscores,.25))) if len(bscores)>1 else 1.
        atom=np.asarray(counts[ix]);pen=[composition(properties[a][q],atom,stats) for a in ('pretrained','acquisition','scratch')]
        ppm=np.min(abs(mass[ix,None]-observed['neutral'][q])/observed['precursor'][q]*1e6,axis=1) if len(ix) else np.empty(0)
        pen.append((ppm/20)**2);pen.append(composition(properties['pretrained'][perm[q]],atom,stats));penalty=np.column_stack(pen)
        assert np.isfinite(raw).all() and np.isfinite(penalty).all() and (penalty>=0).all()
        arrays['rep_ids'].append(ix.astype(np.int32));arrays['keys'].append(gids[ix]);arrays['fp'].append(raw);arrays['penalties'].append(penalty)
        offsets.append(offsets[-1]+len(ix));scales.append(scale)
        if (q+1)%256==0:
            state('FEATURES_'+panel.upper(),active_process=True,pid=os.getpid(),queries_done=q+1,queries_total=len(logits));log('FEATURE_PROGRESS',panel=panel,queries=q+1)
    path=out/f'{panel}.npz'
    np.savez_compressed(path,**{k:np.concatenate(v) for k,v in arrays.items()},offsets=np.array(offsets,np.int64),scale=np.array(scales),permutation=perm,
        base_ids=base['ids'],base_scores=base['scores'],base_offsets=base['offsets'])
    m=dict(utc=utc(),panel=panel,queries=len(logits),seconds=time.monotonic()-start,sha256=sha(path),representations=offsets[-1],
        baseline_score_max_error=max_error,permuted_queries=int((perm!=np.arange(len(perm))).sum()),query_labels_read=False,
        feature='cached GPU predictions plus public candidate properties; no query formula')
    save(out/f'{panel}.json',m);log('FEATURES_FROZEN',panel=panel,seconds=m['seconds']);return m
