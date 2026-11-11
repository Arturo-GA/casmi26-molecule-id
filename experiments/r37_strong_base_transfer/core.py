"""Candidate scores, rank fusion and metrics, independent of query answers."""
from common import *
import numpy as np,pandas as pd,pyarrow as pa
pa.set_cpu_count(1);pa.set_io_thread_count(1)

def model_ranks(scores):
    _,inv,counts=np.unique(-np.asarray(scores,float),return_inverse=True,return_counts=True)
    last=np.cumsum(counts);first=last-counts+1
    return ((first+last)/2)[inv]

def fuse(pool,scores,arm,alpha):
    n=len(pool['identities']);order=np.arange(n,dtype=np.int32)
    if alpha==0 or pool['protected']:return order
    eligible=np.array([item['supported'] for item in pool['identities']],bool)
    if arm in ('fp_isomer','permuted_isomer'):
        groups={}
        for i,item in enumerate(pool['identities']):
            if eligible[i]:groups.setdefault(item['formula'],[]).append(i)
        groups=[np.array(g,int) for g in groups.values()]
    else:groups=[np.flatnonzero(eligible)]
    for slots in groups:
        if len(slots)<2:continue
        base=np.arange(1,len(slots)+1,dtype=float);ranks=model_ranks(scores[slots])
        values=(1-alpha)/(3+base)+alpha/(3+ranks)
        order[slots]=slots[np.lexsort((slots,-values))]
    assert np.array_equal(np.sort(order),np.arange(n))
    assert np.array_equal(order[~eligible],np.flatnonzero(~eligible))
    if arm in ('fp_isomer','permuted_isomer'):
        assert [pool['identities'][i]['formula'] for i in order]==[p['formula'] for p in pool['identities']]
    return order

def metric(order,true_position):
    if true_position<0:return np.zeros(5),0
    rank=int(np.flatnonzero(order==true_position)[0])+1
    return np.array([1/rank if rank<=25 else 0.,rank==1,rank<=3,rank<=25,1.]),rank

def summary(values):
    return dict(n=len(values),**{name:float(values[:,i].mean()) if len(values) else None for i,name in enumerate(METRICS)})

def bootstrap(delta,groups):
    if delta.ndim==1:delta=delta[:,None]
    unique,inv,counts=np.unique(groups,return_inverse=True,return_counts=True)
    sums=np.zeros((len(unique),delta.shape[1]));np.add.at(sums,inv,delta)
    rng=np.random.default_rng(37037);draws=[]
    for _ in range(50):
        selected=rng.integers(len(unique),size=(100,len(unique)))
        draws.append(sums[selected].sum(1)/counts[selected].sum(1)[:,None])
    return np.quantile(np.concatenate(draws),[.025,.975],axis=0).T

def guards(values,base,rare):
    return dict(recall25=bool(values[:,3].mean()>=base[:,3].mean()-.005),
        top1=bool(values[:,1].mean()>=base[:,1].mean()-.01),
        rare=bool(values[rare,0].mean()>=base[rare,0].mean()-.02) if rare.sum()>=20 else True,
        rare_applied=int(rare.sum())>=20)

def prepare_scores():
    start=time.monotonic();assert not (HERE/'score_freeze.json').exists()
    pools=read(HERE/'inputs/candidate_pools.json');data=load_npz(HERE/'inputs/spectra.npz')
    reps=pd.read_parquet(HERE/'inputs/representations.parquet');bits=np.load(HERE/'inputs/fingerprints.npy')
    logits={arm:np.load(HERE/f'predictions/{arm}_query_logits.npy',mmap_mode='r') for arm in ('pretrained','scratch','acquisition')}
    all_scores={a:[] for a in ARMS};offsets=[0];scales=[]
    for qi,pool in enumerate(pools):
        repids=np.array(sorted({r for item in pool['identities'] for r in item['representations']}),int)
        lookup={int(v):i for i,v in enumerate(repids)};x=np.unpackbits(bits[repids],axis=1).astype(float)
        fp={arm:x@np.asarray(v[qi],float) for arm,v in logits.items()}
        qrows=np.flatnonzero(data['query']==qi)
        ppm=np.min(abs(reps.mass.to_numpy()[repids,None]-data['neutral'][qrows][None,:])/data['precursor'][qrows][None,:]*1e6,axis=1)
        groupids=[np.array([lookup[r] for r in item['representations']],int) for item in pool['identities']]
        primary=np.array([fp['pretrained'][g].max() for g in groupids]);supported=np.array([i['supported'] for i in pool['identities']])
        good=primary[supported];scale=max(1.,float(np.quantile(good,.75)-np.quantile(good,.25))) if len(good)>1 else 1.;scales.append(scale)
        values=dict(fp=primary,fp_isomer=primary,
            fp_mass16=np.array([(fp['pretrained'][g]-16*scale*(ppm[g]/20)**2).max() for g in groupids]),
            mass=np.array([-ppm[g].min() for g in groupids]),
            acquisition=np.array([fp['acquisition'][g].max() for g in groupids]),
            scratch=np.array([fp['scratch'][g].max() for g in groupids]))
        for arm in ARMS:
            assert np.isfinite(values[arm]).all();all_scores[arm].append(values[arm])
        offsets.append(offsets[-1]+len(primary))
    scores={a:np.concatenate(v) for a,v in all_scores.items()}
    np.savez_compressed(HERE/'predictions/candidate_scores.npz',**scores,offsets=np.array(offsets),scale=np.array(scales))
    orders={}
    for arm in ARMS:
        grid=[]
        for alpha in ALPHAS:
            grid.append(np.concatenate([fuse(p,scores[arm][offsets[q]:offsets[q+1]],arm,alpha) for q,p in enumerate(pools)]))
        orders[arm]=np.stack(grid)
    np.savez_compressed(HERE/'predictions/ranking_grid.npz',**orders,offsets=np.array(offsets))
    result=dict(status='SCORES_AND_RANKINGS_FROZEN_BEFORE_SELECTION_LABELS',utc=utc(),seconds=time.monotonic()-start,
        files={name:sha(HERE/'predictions'/name) for name in ('candidate_scores.npz','ranking_grid.npz')},
        prediction_freeze_sha256=sha(HERE/'prediction_freeze.json'),query_labels_read=False,grid=list(ALPHAS))
    save(HERE/'score_freeze.json',result);log('RANKING_GRID_FROZEN',seconds=result['seconds'])
