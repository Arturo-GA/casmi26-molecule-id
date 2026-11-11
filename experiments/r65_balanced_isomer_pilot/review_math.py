"""Post-run independent metric arithmetic and source/receipt verification."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from commone import *
import numpy as np,pandas as pd,pyarrow as pa
pa.set_cpu_count(1);pa.set_io_thread_count(1)

def npz(path):
    with np.load(path) as z:return {k:z[k] for k in z.files}

def rank_metric(score,t):
    if t is None:return np.zeros(3)
    better=int(np.sum(score>score[t]+1e-6));ties=int(np.sum(abs(score-score[t])<=1e-6));assert ties>0
    ranks=better+np.arange(1,ties+1)
    return np.array([np.where(ranks<=25,1./ranks,0.).mean(),(ranks==1).mean(),(ranks<=25).mean()])

def main():
    assert not(E/'REVIEW_AUDIT.json').exists()
    result=c.read(E/'RESULTS.json');trained=c.read(E/'TRAINING_COMPLETE.json');scores=c.read(E/'SCORE_FREEZE.json')
    assert c.read(E/'WEIGHT_AUDIT.json')['status']=='PASS_ALLOWED_PARAMETER_CHANGES'
    for n,h in c.read(E/'RUN_FREEZE.json')['files'].items():assert c.sha(c.ROOT/n)==h,n
    for manifest in (trained,scores):
        for n,h in manifest['files'].items():assert c.sha(E/n)==h,n
    assert c.read(E/'RUN_FREEZE.json')['utc']<c.read(E/'STARTED.json')['utc']<trained['utc']<scores['utc']<c.read(E/'EVALUATION_JOIN.json')['utc']<result['utc']
    events=[c.c.json.loads(v) for v in (E/'training.jsonl').read_text().splitlines()];cfg=c.read(E/'config.json')
    assert [v['step'] for v in events]==list(range(1,cfg['steps']+1))
    assert events[-1]['spectral_presentations']==9216
    assert all(set(v['arms'])==set(ARMS) for v in events)
    assert all(v['arms']['pair_unfrozen']['encoder_gradient_norm']>0 for v in events)
    assert all(v['arms'][n]['logit_drift']==0 for v in events for n in ('ordinary','pair_frozen'))
    losses={n:dict(first100=float(np.mean([v['arms'][n]['ranking_loss'] for v in events[:100]])),
        last100=float(np.mean([v['arms'][n]['ranking_loss'] for v in events[-100:]]))) for n in ARMS}
    assert max(trained['peak_gpu_gib'],scores['peak_gpu_gib'])<=6
    frame=pd.read_csv(E/'per_query.csv');assert len(frame)==26112 and not frame.duplicated(['panel','index','arm']).any()
    assert c.sha(E/'per_query.csv')==result['per_query_sha256']
    index=frame.set_index(['panel','index','arm']);metric_names=['mrr25','top1','recall25'];error=0.
    for (panel,name),g in frame.groupby(['panel','arm']):
        expected=result['reports'][f'{panel}/{name}'];assert len(g)==expected['n']
        error=max(error,max(abs(g[m].mean()-expected[m]) for m in metric_names))
    old=npz(C/'outer_scores.npz');new=npz(E/'outer_scores.npz')
    assert np.array_equal(old['ids'],new['ids']) and np.array_equal(old['offsets'],new['offsets'])
    assert c.read(E/'BACKEND_FULL_AUDIT.json')['all_scientific_arms_same_math_backend']
    for n,h in c.read(E/'REPAIR_FREEZE.json')['files'].items():assert c.sha(c.ROOT/n)==h,n
    keys=np.unique(pd.read_parquet(c.R35/'catalogue/representations.parquet',columns=['key']).key.to_numpy())
    meta=pd.read_parquet(c.R32/'data/training_identities.parquet');ids=np.load(c.R34/'inputs/development_ids.npy')
    names=list(ARMS)+['baseline','frozen']
    for q,i in enumerate(ids):
        lo,hi=new['offsets'][q:q+2];hit=np.flatnonzero(keys[new['ids'][lo:hi]]==meta.iloc[int(i)].key);t=int(hit[0]) if len(hit) else None
        for name in names:error=max(error,float(abs(rank_metric(new[name][lo:hi],t)-index.loc[('outer4096',q,name),metric_names].to_numpy(float)).max()))
    raw=npz(E/'external_scores.npz');orders=npz(E/'external_orders.npz');pools=c.read(c.R37/'inputs/candidate_pools.json')
    labels={v['molecule_id']:v for v in c.read(c.R10/'upload/labels.json')}
    for q,pool in enumerate(pools):
        kk=[v['key'] for v in pool['identities']];answer=labels[pool['molecule_id']]['key'];true=kk.index(answer) if answer in kk else None
        eligible=np.flatnonzero([v['supported'] for v in pool['identities']]);hit=np.flatnonzero(eligible==true) if true is not None else [];t=int(hit[0]) if len(hit) else None
        lo,hi=raw['offsets'][q:q+2]
        for name in names:
            order=orders[name][lo:hi];assert order[0]==0 and np.array_equal(np.sort(order),np.arange(len(kk)))
            rank=int(np.flatnonzero(order==true)[0])+1 if true is not None else 10**9
            fused=np.array([1/rank if rank<=25 else 0.,float(rank==1),float(rank<=25)])
            for panel,value in [('external_raw512',rank_metric(raw[name][lo:hi][eligible],t)),('external_fused512',fused)]:
                error=max(error,float(abs(value-index.loc[(panel,q,name),metric_names].to_numpy(float)).max()))
    pairs=npz(E/'pair_scores.npz');reference=npz(D/'scores.npz');ptable=pd.read_csv(E/'per_pair_case.csv')
    assert len(ptable)==50985 and not ptable.duplicated(['case','arm']).any()
    assert c.sha(E/'per_pair_case.csv')==result['per_pair_sha256']
    assert c.read(E/'SCORE_FREEZE.json')['backend']=='math_all_arms'
    for name in ARMS:assert np.array_equal(pairs[name+'_swap'],pairs['baseline']+(pairs[name]-pairs['baseline'])[:,::-1,:])
    for name,values in pairs.items():
        a=values[:,0,0]-values[:,0,1];b=values[:,1,1]-values[:,1,0]
        both=((a>1e-6)&(b>1e-6)).astype(float)
        accuracy=((a>1e-6).astype(float)+(b>1e-6).astype(float)+.5*(abs(a)<=1e-6)+.5*(abs(b)<=1e-6))/2
        found=ptable[ptable.arm==name].sort_values('case')
        error=max(error,float(abs(found.both_correct-both).max()),float(abs(found.direction_accuracy-accuracy).max()))
    assert error<1e-10,error
    out=dict(status='PASS_WEIGHTS_RECEIPTS_METRICS_AND_COUNTERFACTUAL',utc=c.utc(),ranking_rows=len(frame),pair_rows=len(ptable),
        steps=len(events),metric_replay_error=error,raw_baseline_recomputed_same_weights_same_backend=True,swapped_increment_exact=True,
        external_top1_preserved=True,losses_descriptive_only=losses,
        last100_logit_drift=float(np.mean([v['arms']['pair_unfrozen']['logit_drift'] for v in events[-100:]])),
        results_sha256=c.sha(E/'RESULTS.json'),review_script_sha256=c.sha(Path(__file__)),independent_reviewer=False)
    c.save(E/'REVIEW_AUDIT.json',out);cycle('COMPLETE_REVIEWED',scientific_status=result['decision']);state('COMPLETE_REVIEWED',active_process=False,results='RESULTS.json')
    print(c.c.json.dumps(out),flush=True)

if __name__=='__main__':main()
