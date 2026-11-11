"""Post-run receipt and independent tie-metric replay; no model selection."""
import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from commonc import *
import numpy as np,pandas as pd,pyarrow as pa
pa.set_cpu_count(1);pa.set_io_thread_count(1)

def tie_metric(scores,true):
    if true is None:return np.zeros(3)
    v=np.asarray(scores);target=v[true]
    better=int(np.sum(v>target+1e-6));equal=int(np.sum(abs(v-target)<=1e-6))
    assert equal>=1
    ranks=better+np.arange(1,equal+1)
    return np.array([np.where(ranks<=25,1./ranks,0.).mean(),(ranks==1).mean(),(ranks<=25).mean()])

def npz(path):
    with np.load(path) as z:return {k:z[k] for k in z.files}

def main():
    assert not(C/'REVIEW_AUDIT.json').exists()
    verify('RUN_FREEZE.json');verify()
    res=c.read(C/'RESULTS.json');trained=c.read(C/'TRAINING_COMPLETE.json');scores=c.read(C/'SCORE_FREEZE.json')
    assert c.read(C/'RUN_FREEZE.json')['utc']<c.read(C/'STARTED.json')['utc']<trained['utc']<scores['utc']<c.read(C/'LABEL_JOIN.json')['utc']<res['utc']
    for item in (trained,scores):
        for n,h in item['files'].items():assert c.sha(C/n)==h,n
    assert c.sha(C/'per_query.csv')==res['per_query_sha256']
    events=[json.loads(s) for s in (C/'training.jsonl').read_text().splitlines()]
    assert [e['step'] for e in events]==list(range(1,2401)) and events[-1]['views']==75642
    assert all(set(e['arms'])==set(NEW_ARMS) for e in events)
    initial=[v['ranking_loss'] for v in events[0]['arms'].values()]
    assert max(initial)-min(initial)<1e-12
    losses={name:dict(first200_mean=float(np.mean([e['arms'][name]['ranking_loss'] for e in events[:200]])),
                     last200_mean=float(np.mean([e['arms'][name]['ranking_loss'] for e in events[-200:]]))) for name in NEW_ARMS}
    assert trained['encoder_unchanged'] and max(scores['peak_gpu_gib'],trained['peak_gpu_gib'])<=6
    df=pd.read_csv(C/'per_query.csv');assert len(df)==51200
    assert not df.duplicated(['panel','index','arm']).any()
    mets=['mrr25','top1','recall25'];maximum=0.
    for (panel,name),g in df.groupby(['panel','arm']):
        report=res['reports'][f'{panel}/{name}'];assert len(g)==report['n']
        maximum=max(maximum,max(abs(g[m].mean()-report[m]) for m in mets))
    for kind in ('query','prior'):
        original=df[df.arm.isin([f'{kind}_{s}' for s in SEEDS])]
        mean=original.groupby(['panel','index'])[mets].mean().sort_index()
        actual=df[df.arm==f'mean_{kind}'].set_index(['panel','index']).sort_index()[mets]
        assert np.array_equal(mean.index,actual.index)
        maximum=max(maximum,float(abs(mean.to_numpy()-actual.to_numpy()).max()))
    meta=pd.read_parquet(c.R32/'data/training_identities.parquet')
    keys=np.unique(pd.read_parquet(c.R35/'catalogue/representations.parquet',columns=['key']).key.to_numpy())
    indexed=df.set_index(['panel','index','arm'])
    for panel in ('outer','internal'):
        arr=npz(C/f'{panel}_scores.npz');old=npz((B if panel=='outer' else A)/f'{panel}_scores.npz')
        assert np.array_equal(arr['ids'],old['ids']) and np.array_equal(arr['offsets'],old['offsets'])
        assert np.array_equal(arr['query_65065'],old['global']) and np.array_equal(arr['frozen'],old['frozen'])
        ids=np.load(c.R34/'inputs/development_ids.npy' if panel=='outer' else c.R63/'inputs/internal_ids.npy')
        for q,i in enumerate(ids):
            lo,hi=arr['offsets'][q:q+2];hit=np.flatnonzero(keys[arr['ids'][lo:hi]]==meta.iloc[int(i)].key)
            true=int(hit[0]) if len(hit) else None
            for name in list(ARMS)+['frozen']:
                expected=indexed.loc[('outer4096' if panel=='outer' else 'internal512',q,name),mets].to_numpy(float)
                maximum=max(maximum,float(abs(tie_metric(arr[name][lo:hi],true)-expected).max()))
    pools=c.read(c.R37/'inputs/candidate_pools.json');labels={v['molecule_id']:v for v in c.read(c.R10/'upload/labels.json')}
    raw=npz(C/'external_scores.npz');order=npz(C/'external_orders.npz')
    old=npz(A/'external_scores.npz');oldorder=npz(A/'external_orders.npz')
    assert np.array_equal(raw['query_65065'],old['global']) and np.array_equal(order['query_65065'],oldorder['global'])
    for q,pool in enumerate(pools):
        kk=[v['key'] for v in pool['identities']];answer=labels[pool['molecule_id']]['key']
        true=kk.index(answer) if answer in kk else None
        eligible=np.flatnonzero([v['supported'] for v in pool['identities']])
        hit=np.flatnonzero(eligible==true) if true is not None else [];t=int(hit[0]) if len(hit) else None
        lo,hi=raw['offsets'][q:q+2]
        for name in list(ARMS)+['frozen']:
            r=order[name][lo:hi];assert r[0]==0 and np.array_equal(np.sort(r),np.arange(len(kk)))
            rank=int(np.flatnonzero(r==true)[0])+1 if true is not None else 10**9
            fused=np.array([1/rank if rank<=25 else 0.,float(rank==1),float(rank<=25)])
            for panel,m in [('external_raw512',tie_metric(raw[name][lo:hi][eligible],t)),('external_fused512',fused)]:
                expected=indexed.loc[(panel,q,name),mets].to_numpy(float)
                maximum=max(maximum,float(abs(expected-m).max()))
    assert maximum<1e-12,maximum
    out=dict(status='PASS_RECEIPTS_AND_INDEPENDENT_METRIC_REPLAY',utc=c.utc(),rows=len(df),steps=len(events),
             maximum_metric_error=maximum,seed_aggregation_checked=True,initial_losses_equal=True,
             encoder_unchanged=True,reused_scores_exact=True,external_top1_protection_exact=True,
             losses_descriptive_only=losses,review_script_sha256=c.sha(Path(__file__)),
             results_sha256=c.sha(C/'RESULTS.json'),no_training=True,no_new_labels=True)
    c.save(C/'REVIEW_AUDIT.json',out)
    print(json.dumps(out),flush=True)

if __name__=='__main__':main()
