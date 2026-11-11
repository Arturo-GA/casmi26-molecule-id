"""Frozen-model evaluation; all panels here are previously observed development."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from r42_common import *
import numpy as np,pandas as pd,pyarrow as pa
pa.set_cpu_count(1);pa.set_io_thread_count(1)
METRICS=('mrr25','top1','top3','recall25')
def metric(s,i):
    if i<0:return np.zeros(4)
    before=int((s>s[i]+1e-6).sum());ties=int((abs(s-s[i])<=1e-6).sum());r=np.arange(before+1,before+ties+1,dtype=float)
    return np.array([np.where(r<=25,1/r,0).mean(),(r==1).mean(),(r<=3).mean(),(r<=25).mean()])
def grouped(raw,keys):
    unique,inv=np.unique(keys,return_inverse=True);v=np.full((len(unique),raw.shape[1]),-np.inf);np.maximum.at(v,inv,raw);return unique,v
def summary(x):return dict(n=len(x),**{k:float(x[:,j].mean()) if len(x) else None for j,k in enumerate(METRICS)})
def compare(v,b,groups):
    d=v-b;_,inverse,counts=np.unique(groups,return_inverse=True,return_counts=True);s=np.zeros((len(counts),4));np.add.at(s,inverse,d)
    rng=np.random.default_rng(42042);draws=[]
    for _ in range(50):
        ix=rng.integers(len(counts),size=(100,len(counts)));draws.append(s[ix].sum(1)/counts[ix].sum(1)[:,None])
    ci=np.quantile(np.concatenate(draws),[.025,.975],axis=0).T
    return {k:dict(delta=float(d[:,j].mean()),ci95=ci[j].tolist()) for j,k in enumerate(METRICS)}
def own(preflight,out):
    roster=pd.read_parquet(R32/'data/training_identities.parquet');ids=np.load(R34/'inputs/development_ids.npy');r=roster.iloc[ids].reset_index(drop=True)
    allkeys=np.array(read(R35/'ranking/identity_keys.json'));lookup={k:i for i,k in enumerate(allkeys)};truth=np.array([lookup[k] for k in r.key])
    f=loadz(R36/'features/development.npz');fps=np.load(R35/'catalogue/fingerprints.npy',mmap_mode='r');formulas={int(k):v for k,v in read(R41/'formula_cache.json').items()}
    logits={a:np.load(R34/'evaluation/development/best_internal_pretrained_logits.npy' if preflight else HERE/f'predictions/{a}_development.npy',mmap_mode='r') for a in ARMS}
    names=('initial',)+ARMS;primary=np.zeros((4,len(ids),4));conditional=np.zeros_like(primary);eligible=np.zeros(len(ids),bool)
    allscores=[];allids=[];offsets=[0];cscores=[];ckeys=[];coffsets=[0]
    for q in range(len(ids)):
        lo,hi=f['offsets'][q:q+2];rep=f['rep_ids'][lo:hi];keys=f['keys'][lo:hi]
        same=np.array([formulas[int(v)]==r.iloc[q].formula for v in rep]);x=np.unpackbits(fps[rep],axis=1).astype(float)
        raw=np.c_[f['fp'][lo:hi],x@np.stack([np.asarray(logits[a][q],float) for a in ARMS],axis=1)]
        unique,v=grouped(raw,keys);hit=np.flatnonzero(unique==truth[q]);ix=int(hit[0]) if len(hit) else -1
        for j in range(4):primary[j,q]=metric(v[:,j],ix)
        sk,sv=grouped(raw[same],keys[same]);hit=np.flatnonzero(sk==truth[q]);ix=int(hit[0]) if len(hit) else -1
        eligible[q]=len(sk)>=2 and ix>=0
        for j in range(4):conditional[j,q]=metric(sv[:,j],ix)
        cscores.append(sv);ckeys.append(sk);coffsets.append(coffsets[-1]+len(sk))
        allscores.append(v);allids.append(unique);offsets.append(offsets[-1]+len(unique))
    np.savez_compressed(out/'own_metrics.npz',primary=primary,conditional=conditional,eligible=eligible)
    np.savez_compressed(out/'own_scores.npz',scores=np.concatenate(allscores),keys=np.concatenate(allids),offsets=np.array(offsets))
    np.savez_compressed(out/'conditional_scores.npz',scores=np.concatenate(cscores),keys=np.concatenate(ckeys),offsets=np.array(coffsets))
    with np.load(ROOT/'experiments/r38_metadata_robustness/evaluation/per_query.npz') as z:
        np.testing.assert_allclose(primary[0],z['primary'][0],atol=1e-10,rtol=0)
    if preflight:np.testing.assert_allclose(primary,np.broadcast_to(primary[0],primary.shape),atol=1e-10,rtol=0)
    groups=r.scaffold_group.to_numpy();reports={}
    for j,a in enumerate(names):
        reports[a]=dict(open=summary(primary[j]),conditional=summary(conditional[j,eligible]),rare=summary(primary[j,r.rare.to_numpy(bool)]))
    contrasts={}
    for j,a in enumerate(names[:-1]):
        contrasts[a]=dict(open=compare(primary[-1],primary[j],groups),conditional=compare(conditional[-1,eligible],conditional[j,eligible],groups[eligible]))
    gates={}
    for a in ('continue','random_bits'):
        c=contrasts[a];gates[a]=dict(conditional_delta=c['conditional']['mrr25']['delta']>=.005,
           conditional_ci=c['conditional']['mrr25']['ci95'][0]>0,
           open_mrr=c['open']['mrr25']['delta']>=-.01,open_top1=c['open']['top1']['delta']>=-.01)
    guards_initial=all(contrasts['initial']['open'][m]['delta']>=-.01 for m in ('mrr25','top1'))
    passed=guards_initial and all(all(v.values()) for v in gates.values())
    result=dict(status='POSITIVE_COMPONENT_DEVELOPMENT' if passed else 'TARGETED_BIT_INCREMENT_NOT_ESTABLISHED',names=names,
      reports=reports,contrasts=contrasts,gates=gates,initial_open_guard=guards_initial,eligible=int(eligible.sum()),observed=True)
    save(out/'own_results.json',result);return result,logits,r
def external(preflight,out):
    sys.path.insert(0,str(R37));from core import fuse,metric as order_metric
    pools=read(R37/'inputs/candidate_pools.json');packed=np.load(R37/'inputs/fingerprints.npy');old=loadz(R37/'predictions/candidate_scores.npz')
    alpha=read(HERE/'config.json')['external_alpha'];logits={a:np.load(R37/'predictions/pretrained_query_logits.npy' if preflight else HERE/f'predictions/{a}_external_query.npy',mmap_mode='r') for a in ARMS}
    names=['base','initial']+list(ARMS)+['solo_'+a for a in ARMS];orders={a:[] for a in names};scores={a:[] for a in ARMS}
    for q,pool in enumerate(pools):
        reps=np.array(sorted({r for i in pool['identities'] for r in i['representations']}));lookup={int(r):i for i,r in enumerate(reps)};x=np.unpackbits(packed[reps],axis=1).astype(float)
        raw=x@np.stack([np.asarray(logits[a][q],float) for a in ARMS],axis=1);lo,hi=old['offsets'][q:q+2]
        orders['base'].append(np.arange(len(pool['identities']),dtype=np.int32));orders['initial'].append(fuse(pool,old['fp'][lo:hi],'fp',alpha))
        for j,a in enumerate(ARMS):
            v=np.array([max(raw[lookup[r],j] for r in i['representations']) for i in pool['identities']]);scores[a].append(v)
            orders[a].append(fuse(pool,v,'fp',alpha));orders['solo_'+a].append(fuse(pool,v,'fp',1.))
    frozen={a:np.concatenate(v) for a,v in orders.items()};np.savez_compressed(out/'external_orders.npz',**frozen,offsets=old['offsets'])
    np.savez_compressed(out/'external_scores.npz',**{a:np.concatenate(v) for a,v in scores.items()},offsets=old['offsets'])
    labels={v['molecule_id']:v for v in read(ROOT/'experiments/r10_r8_confirmation_0479_gpu/upload/labels.json')}
    rows=np.array([q for q,p in enumerate(pools) if labels[p['molecule_id']]['split']=='confirmation']);groups=np.array([labels[pools[q]['molecule_id']]['scaffold'] for q in rows])
    per={};ranks={}
    for a,joined in frozen.items():
        v=[];rank=[]
        for q,pool in enumerate(pools):
            lo,hi=old['offsets'][q:q+2];keys=[i['key'] for i in pool['identities']];key=labels[pool['molecule_id']]['key'];ix=keys.index(key) if key in keys else -1
            metric_value,rank_value=order_metric(joined[lo:hi],ix);v.append(metric_value[:4]);rank.append(rank_value)
        per[a]=np.array(v);ranks[a]=np.array(rank)
    ref=loadz(R37/'evaluation/per_query.npz');np.testing.assert_allclose(per['base'],ref['base'][:,:4],atol=0,rtol=0)
    if preflight:
        grid=loadz(R37/'predictions/ranking_grid.npz');np.testing.assert_array_equal(frozen['initial'],grid['fp'][3])
        for a in ARMS:np.testing.assert_array_equal(frozen[a],frozen['initial'])
    np.savez_compressed(out/'external_metrics.npz',**per,**{a+'_ranks':v for a,v in ranks.items()},evaluation_rows=rows)
    reports={a:dict(observed384=summary(v[rows]),all512=summary(v),versus_base=compare(v[rows],per['base'][rows],groups)) for a,v in per.items()}
    result=dict(status='DESCRIPTIVE_ALREADY_OBSERVED',alpha=alpha,weight_search=False,base_public_lineage=.479,
       latest_public_score=.480,matched_0480=False,reports=reports,top1_free_to_change=True)
    save(out/'external_results.json',result);return result
def permutation(logits,roster,out):
    pairs=np.load(R34/'inputs/development_pairs.npy');ad=np.load(R32/'data/adduct.npy',mmap_mode='r')[pairs];ins=np.load(R32/'data/instrument.npy',mmap_mode='r')[pairs]
    buckets={}
    for q in range(len(pairs)):
        signature=(roster.iloc[q].formula,tuple(sorted(zip(ad[q].tolist(),ins[q].tolist()))));buckets.setdefault(signature,[]).append(q)
    perm=np.arange(len(pairs))
    for qs in buckets.values():
        qs=sorted(qs,key=lambda q:hashlib.sha256(('R42-control|'+roster.iloc[q].key).encode()).hexdigest())
        for j,q in enumerate(qs):perm[q]=qs[j-1]
    f=loadz(R36/'features/development.npz');fps=np.load(R35/'catalogue/fingerprints.npy',mmap_mode='r');keys=read(R35/'ranking/identity_keys.json');lookup={k:i for i,k in enumerate(keys)};per=[]
    for q in range(len(pairs)):
        lo,hi=f['offsets'][q:q+2];x=np.unpackbits(fps[f['rep_ids'][lo:hi]],axis=1).astype(float);raw=x@np.asarray(logits['discriminative_bits'][perm[q]],float)
        k,v=grouped(raw[:,None],f['keys'][lo:hi]);hit=np.flatnonzero(k==lookup[roster.iloc[q].key]);per.append(metric(v[:,0],int(hit[0]) if len(hit) else -1))
    per=np.array(per);moved=perm!=np.arange(len(perm));np.savez_compressed(out/'permuted_control.npz',metrics=per,permutation=perm)
    return dict(changed_queries=int(moved.sum()),all=summary(per),changed=summary(per[moved]),formula_used_for_control_only=True)
def main():
    preflight='--initial-check' in sys.argv;out=HERE/('checks/initial_evaluation' if preflight else 'evaluation/final');out.mkdir(parents=True,exist_ok=True)
    assert not (out/'RESULTS.json').exists();start=time.monotonic()
    if not preflight:
        freeze=read(HERE/'prediction_freeze.json')
        for name,h in freeze['files'].items():assert sha(HERE/'predictions'/name)==h
    primary,logits,roster=own(preflight,out);ext=external(preflight,out)
    perm=permutation(logits,roster,out) if not preflight and primary['status']=='POSITIVE_COMPONENT_DEVELOPMENT' else None
    result=dict(status='PASS_INITIAL_REPLAY' if preflight else primary['status'],utc=utc(),seconds=time.monotonic()-start,own=primary,external=ext,
       permutation=perm,observed_development_only=True,sealed_reserves_read=False,submission_ready=False,
       next='Audit matched controls and source pins, then test on 0.480 if useful; otherwise select new hypothesis without retuning this panel.')
    save(out/'RESULTS.json',result)
    if not preflight:save(HERE/'RESULTS.json',result);state('COMPLETE_PENDING_AUDIT',active_process=False,pid=None)
    log('EVALUATION_COMPLETE',status=result['status'],seconds=result['seconds'],gates=primary['gates'])
if __name__=='__main__':main()
