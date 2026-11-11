import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from r39_common import *
import numpy as np,pandas as pd,pyarrow as pa
pa.set_cpu_count(1);pa.set_io_thread_count(1)

def metric(scores,index):
    if index<0:return np.zeros(4)
    value=scores[index];before=int((scores>value+1e-6).sum());ties=int((abs(scores-value)<=1e-6).sum());r=np.arange(before+1,before+ties+1,dtype=float)
    return np.array([np.where(r<=25,1/r,0).mean(),(r<=1).mean(),(r<=3).mean(),(r<=25).mean()])

def summary(v):return dict(n=len(v),**{k:float(v[:,i].mean()) if len(v) else None for i,k in enumerate(METRICS)})
def bootstrap(delta,groups):
    if delta.ndim==1:delta=delta[:,None]
    _,inverse,counts=np.unique(groups,return_inverse=True,return_counts=True);totals=np.zeros((len(counts),delta.shape[1]));np.add.at(totals,inverse,delta)
    rng=np.random.default_rng(39039);draws=[]
    for _ in range(50):
        ix=rng.integers(len(counts),size=(100,len(counts)));draws.append(totals[ix].sum(1)/counts[ix].sum(1)[:,None])
    return np.quantile(np.concatenate(draws),[.025,.975],axis=0).T
def compare(value,base,groups):
    delta=value-base;ci=bootstrap(delta,groups)
    return {k:dict(delta=float(delta[:,i].mean()),ci95=ci[i].tolist()) for i,k in enumerate(METRICS)}

def own_evaluation():
    roster=pd.read_parquet(HERE/'inputs/development_roster.parquet');targets=np.load(HERE/'inputs/development_truth.npy')
    feat=load_npz(R36/'features/development.npz');packed=np.load(R35/'catalogue/fingerprints.npy',mmap_mode='r')
    own=np.load(R32/'data/fingerprints_train.npy',mmap_mode='r');ids=np.load(R34/'inputs/development_ids.npy');pools=read(R34/'inputs/development_pools.json')
    eligible=np.array(list(map(len,pools)))>=2;assert eligible.sum()==3556
    variants=[(a,m) for a in ARMS for m in MODES];names=[a+'__'+m for a,m in variants]
    logits=[np.load(HERE/f'predictions/{a}_{m}.npy',mmap_mode='r') for a,m in variants]
    primary=np.zeros((8,4096,4));closed=np.zeros_like(primary);all_scores=[];all_ids=[];offsets=[0];closed_scores=[];closed_offsets=[0]
    for q in range(4096):
        lo,hi=feat['offsets'][q:q+2];bits=np.unpackbits(packed[feat['rep_ids'][lo:hi]],axis=1).astype(float)
        matrix=np.stack([np.asarray(x[q],float) for x in logits],axis=1);raw=bits@matrix
        keys,inv=np.unique(feat['keys'][lo:hi],return_inverse=True);scores=np.full((len(keys),8),-np.inf);np.maximum.at(scores,inv,raw)
        hit=np.flatnonzero(keys==targets[q]);true=int(hit[0]) if len(hit) else -1
        for v in range(8):primary[v,q]=metric(scores[:,v],true)
        cp=pools[q];cs=np.unpackbits(own[cp],axis=1).astype(float)@matrix;truth=cp.index(int(ids[q]))
        for v in range(8):closed[v,q]=metric(cs[:,v],truth)
        all_scores.append(scores);all_ids.append(keys);offsets.append(offsets[-1]+len(keys));closed_scores.append(cs);closed_offsets.append(closed_offsets[-1]+len(cp))
    np.savez_compressed(HERE/'evaluation/development_scores.npz',scores=np.concatenate(all_scores),ids=np.concatenate(all_ids),offsets=np.array(offsets))
    np.savez_compressed(HERE/'evaluation/closed_scores.npz',scores=np.concatenate(closed_scores),offsets=np.array(closed_offsets))
    np.savez_compressed(HERE/'evaluation/development_metrics.npz',primary=primary,closed=closed,eligible=eligible)
    baseline=load_npz(R38/'evaluation/per_query.npz');groups=roster.scaffold_group.to_numpy();rare=roster.rare.to_numpy(bool)
    ce=np.load(R38/'inputs/ce_known.npy');instrument=np.load(R38/'inputs/instrument_known.npy');reports={}
    for v,(a,m) in enumerate(variants):
        mi=MODES.index(m);control=variants.index(('clean_continue',m))
        reports[names[v]]=dict(primary=summary(primary[v]),closed_formula_diagnostic=summary(closed[v,eligible]),
            versus_initial=compare(primary[v],baseline['primary'][mi],groups),
            versus_clean_continue=compare(primary[v],primary[control],groups),
            closed_versus_initial=compare(closed[v,eligible],baseline['conditional'][mi,eligible],groups[eligible]),
            closed_versus_clean_continue=compare(closed[v,eligible],closed[control,eligible],groups[eligible]),
            rare=summary(primary[v,rare]),original_CE_known=summary(primary[v,ce]),original_CE_unknown=summary(primary[v,~ce]),
            original_instrument_known=summary(primary[v,instrument]),original_instrument_unknown=summary(primary[v,~instrument]))
    gain=reports['condition_dropout__hide_both']['versus_clean_continue']['mrr25']
    clean=primary[variants.index(('condition_dropout','original'))];control=primary[variants.index(('clean_continue','original'))];initial=baseline['primary'][0]
    guards={}
    for label,other in [('initial',initial),('clean_continue',control)]:
        guards[label]=dict(mrr=bool(clean[:,0].mean()>=other[:,0].mean()-.01),top1=bool(clean[:,1].mean()>=other[:,1].mean()-.01))
    positive=gain['delta']>=.02 and gain['ci95'][0]>0 and all(all(v.values()) for v in guards.values())
    result=dict(status='POSITIVE_ROBUSTNESS_COMPONENT' if positive else 'ROBUSTNESS_NOT_ESTABLISHED',variants=names,
        primary_contrast='condition_dropout minus clean_continue on hide_both',primary_gain=gain,clean_guards=guards,reports=reports,
        observations=4096,closed_eligible=int(eligible.sum()),rare_queries=int(rare.sum()),observed_development=True,not_Kaggle=True)
    save(HERE/'evaluation/development_results.json',result);return result

def external_evaluation():
    # Import only frozen label-free fusion and order metrics. No weight search.
    sys.path.insert(0,str(R37))
    from core import fuse,metric as order_metric
    pools=read(R37/'inputs/candidate_pools.json');packed=np.load(R37/'inputs/fingerprints.npy')
    old=load_npz(R37/'predictions/candidate_scores.npz');offsets=old['offsets'];alpha=read(HERE/'config.json')['external_fusion_alpha']
    logits={a:np.load(HERE/f'predictions/{a}_external_query.npy',mmap_mode='r') for a in ARMS}
    scores={a:[] for a in ARMS};orders={name:[] for name in ('base','initial','clean_continue','condition_dropout','solo_clean_continue','solo_condition_dropout')}
    for q,pool in enumerate(pools):
        reps=np.array(sorted({r for item in pool['identities'] for r in item['representations']}));lookup={int(r):i for i,r in enumerate(reps)}
        bits=np.unpackbits(packed[reps],axis=1).astype(float);lo,hi=offsets[q:q+2]
        orders['base'].append(np.arange(len(pool['identities']),dtype=np.int32));orders['initial'].append(fuse(pool,old['fp'][lo:hi],'fp',alpha))
        for a in ARMS:
            raw=bits@np.asarray(logits[a][q],float);s=np.array([max(raw[lookup[r]] for r in item['representations']) for item in pool['identities']])
            scores[a].append(s);orders[a].append(fuse(pool,s,'fp',alpha));orders['solo_'+a].append(fuse(pool,s,'fp',1.))
    np.savez_compressed(HERE/'evaluation/external_scores.npz',**{a:np.concatenate(v) for a,v in scores.items()},offsets=offsets)
    frozen_orders={a:np.concatenate(v) for a,v in orders.items()}
    np.savez_compressed(HERE/'evaluation/external_orders.npz',**frozen_orders,offsets=offsets)
    save(HERE/'evaluation/external_predictions_freeze.json',dict(utc=utc(),alpha=alpha,weight_search=False,query_labels_used=False,
        scores_sha256=sha(HERE/'evaluation/external_scores.npz'),orders_sha256=sha(HERE/'evaluation/external_orders.npz')))
    labels={v['molecule_id']:v for v in read(R10/'upload/labels.json')};per={};rank_values={}
    rows=np.array([q for q,p in enumerate(pools) if labels[p['molecule_id']]['split']=='confirmation']);assert len(rows)==384
    groups=np.array([labels[pools[q]['molecule_id']]['scaffold'] for q in rows])
    for a,order in frozen_orders.items():
        values=[];ranks=[]
        for q,pool in enumerate(pools):
            lo,hi=offsets[q:q+2];keys=[v['key'] for v in pool['identities']];key=labels[pool['molecule_id']]['key'];true=keys.index(key) if key in keys else -1
            v,r=order_metric(order[lo:hi],true);values.append(v[:4]);ranks.append(r)
        per[a]=np.array(values);rank_values[a]=np.array(ranks)
    previous=load_npz(R37/'evaluation/per_query.npz');np.testing.assert_allclose(per['base'],previous['base'][:,:4],atol=0,rtol=0)
    np.savez_compressed(HERE/'evaluation/external_metrics.npz',**per,**{a+'_ranks':v for a,v in rank_values.items()},evaluation_rows=rows)
    reports={}
    for a,values in per.items():
        reports[a]=dict(observed384=summary(values[rows]),all512=summary(values),
            versus_base=compare(values[rows],per['base'][rows],groups),versus_initial_same_alpha=compare(values[rows],per['initial'][rows],groups),
            versus_clean_continue=compare(values[rows],per['clean_continue'][rows],groups),
            corrected_top1_vs_base=int(((per['base'][rows,1]==0)&(values[rows,1]==1)).sum()),damaged_top1_vs_base=int(((per['base'][rows,1]==1)&(values[rows,1]==0)).sum()))
    a=reports['condition_dropout'];positive=a['versus_base']['mrr25']['ci95'][0]>0 and a['versus_initial_same_alpha']['mrr25']['ci95'][0]>0
    result=dict(status='EXPLORATORY_INCREMENT' if positive else 'EXTERNAL_INCREMENT_NOT_ESTABLISHED',reports=reports,alpha=alpha,
        weight_search=False,checkpoint_selection_used_external=False,observed384=True,independent_confirmation=False,
        same_R37_protection_and_pool=True,public_submission=False,public_base_reference=.479,local_scores_not_LB=True,
        source_baseline_integrity='R10_DEGRADED_ICE_GL_CANDIDATE_SUPPORT',all_CE_unknown=True)
    save(HERE/'evaluation/external_results.json',result);return result

def main():
    assert not (HERE/'RESULTS.json').exists();start=time.monotonic();freeze=read(HERE/'prediction_freeze.json')
    for name,h in freeze['files'].items():assert sha(HERE/'predictions'/name)==h
    save(HERE/'evaluation/label_join.json',dict(utc=utc(),prediction_freeze_sha256=sha(HERE/'prediction_freeze.json')))
    own=own_evaluation();external=external_evaluation()
    result=dict(status='COMPLETE_PENDING_AUDIT',utc=utc(),seconds=time.monotonic()-start,
        own_status=own['status'],external_status=external['status'],primary_gain=own['primary_gain'],clean_guards=own['clean_guards'],
        training_selection=read(HERE/'TRAINING_COMPLETE.json')['selection'],
        files={p.relative_to(HERE).as_posix():sha(p) for p in (HERE/'evaluation').glob('*') if p.is_file()},
        confirmation_access=False,submission=False,cycle='R30-R39')
    save(HERE/'RESULTS.json',result);state('COMPLETE_PENDING_AUDIT',active_process=False,pid=None,completed_utc=utc(),results_sha256=sha(HERE/'RESULTS.json'))
    log('R39_COMPLETE_PENDING_AUDIT',own=own['status'],external=external['status'],primary_gain=own['primary_gain'])

if __name__=='__main__':main()
