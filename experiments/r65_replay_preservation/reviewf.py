"""Post-run independent metric arithmetic and source/receipt verification."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from commonf import *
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
    assert not(R/'REVIEW_AUDIT.json').exists()
    result=c.read(R/'RESULTS.json');trained=c.read(R/'TRAINING_COMPLETE.json');scores=c.read(R/'SCORE_FREEZE.json')
    assert c.read(R/'WEIGHT_AUDIT.json')['status']=='PASS_ALLOWED_PARAMETER_CHANGES'
    for n,h in c.read(R/'RUN_FREEZE.json')['files'].items():assert c.sha(c.ROOT/n)==h,n
    for manifest in (trained,scores):
        for n,h in manifest['files'].items():assert c.sha(R/n)==h,n
    assert c.read(R/'RUN_FREEZE.json')['utc']<c.read(R/'STARTED.json')['utc']<trained['utc']<scores['utc']<c.read(R/'EVALUATION_JOIN.json')['utc']<result['utc']
    events=[c.c.json.loads(v) for v in (R/'training.jsonl').read_text().splitlines()];cfg=c.read(R/'config.json')
    assert [v['step'] for v in events]==list(range(1,cfg['steps']+1))
    assert events[-1]['spectral_presentations']==18432
    assert events[-1]['pair_spectral_presentations']==9216 and events[-1]['replay_spectral_presentations']==9216
    assert all(set(v['arms'])==set(NEW_ARMS) for v in events)
    assert all(v['arms'][n]['encoder_gradient_norm']>0 for v in events for n in NEW_ARMS)
    losses={n:dict(first100=float(np.mean([v['arms'][n]['pair_ranking_loss'] for v in events[:100]])),
        last100=float(np.mean([v['arms'][n]['pair_ranking_loss'] for v in events[-100:]]))) for n in NEW_ARMS}
    assert max(trained['peak_gpu_gib'],scores['peak_gpu_gib'])<=6
    frame=pd.read_csv(R/'per_query.csv');assert len(frame)==26112 and not frame.duplicated(['panel','index','arm']).any()
    assert c.sha(R/'per_query.csv')==result['per_query_sha256']
    index=frame.set_index(['panel','index','arm']);metric_names=['mrr25','top1','recall25'];error=0.
    for (panel,name),g in frame.groupby(['panel','arm']):
        expected=result['reports'][f'{panel}/{name}'];assert len(g)==expected['n']
        error=max(error,max(abs(g[m].mean()-expected[m]) for m in metric_names))
    old=npz(E/'outer_scores.npz');new=npz(R/'outer_scores.npz')
    assert np.array_equal(old['ids'],new['ids']) and np.array_equal(old['offsets'],new['offsets'])
    assert np.array_equal(new['baseline'],old['baseline']) and np.array_equal(new['frozen'],old['frozen'])
    assert np.array_equal(new['pair_only'],old['pair_unfrozen'])
    keys=np.unique(pd.read_parquet(c.R35/'catalogue/representations.parquet',columns=['key']).key.to_numpy())
    meta=pd.read_parquet(c.R32/'data/training_identities.parquet');ids=np.load(c.R34/'inputs/development_ids.npy')
    names=list(ARMS)+['baseline','frozen']
    for q,i in enumerate(ids):
        lo,hi=new['offsets'][q:q+2];hit=np.flatnonzero(keys[new['ids'][lo:hi]]==meta.iloc[int(i)].key);t=int(hit[0]) if len(hit) else None
        for name in names:error=max(error,float(abs(rank_metric(new[name][lo:hi],t)-index.loc[('outer4096',q,name),metric_names].to_numpy(float)).max()))
    raw=npz(R/'external_scores.npz');orders=npz(R/'external_orders.npz');pools=c.read(c.R37/'inputs/candidate_pools.json')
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
    pairs=npz(R/'pair_scores.npz');reference=npz(E/'pair_scores.npz');ptable=pd.read_csv(R/'per_pair_case.csv')
    assert len(ptable)==50985 and not ptable.duplicated(['case','arm']).any()
    assert c.sha(R/'per_pair_case.csv')==result['per_pair_sha256']
    assert np.array_equal(pairs['baseline'],reference['baseline']) and np.array_equal(pairs['prior'],reference['prior'])
    assert np.array_equal(pairs['pair_only'],reference['pair_unfrozen'])
    for name in ARMS:assert np.array_equal(pairs[name+'_swap'],pairs['baseline']+(pairs[name]-pairs['baseline'])[:,::-1,:])
    for name,values in pairs.items():
        a=values[:,0,0]-values[:,0,1];b=values[:,1,1]-values[:,1,0]
        both=((a>1e-6)&(b>1e-6)).astype(float)
        accuracy=((a>1e-6).astype(float)+(b>1e-6).astype(float)+.5*(abs(a)<=1e-6)+.5*(abs(b)<=1e-6))/2
        found=ptable[ptable.arm==name].sort_values('case')
        error=max(error,float(abs(found.both_correct-both).max()),float(abs(found.direction_accuracy-accuracy).max()))
    assert error<1e-10,error
    out=dict(status='PASS_WEIGHTS_RECEIPTS_METRICS_AND_COUNTERFACTUAL',utc=c.utc(),ranking_rows=len(frame),pair_rows=len(ptable),
        steps=len(events),metric_replay_error=error,raw_baseline_and_pair_control_reused_exact=True,swapped_increment_exact=True,
        external_top1_preserved=True,losses_descriptive_only=losses,
        last100_logit_drift=float(np.mean([v['arms']['replay_kd']['logit_drift'] for v in events[-100:]])),
        results_sha256=c.sha(R/'RESULTS.json'),review_script_sha256=c.sha(Path(__file__)),independent_reviewer=False)
    c.save(R/'REVIEW_AUDIT.json',out);cycle('COMPLETE_REVIEWED',scientific_status=result['decision']);state('COMPLETE_REVIEWED',active_process=False,results='RESULTS.json')
    print(c.c.json.dumps(out),flush=True)

if __name__=='__main__':main()
