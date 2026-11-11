"""Answer join AFTER frozen query-only metric rankings. Observed development."""
import sys
from pathlib import Path
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
from r58_local import ROOT,read,save,sha,utc,loadz,ARMS
import numpy as np,pandas as pd,pyarrow as pa
pa.set_cpu_count(1);pa.set_io_thread_count(1)

def metrics(keys,true):
    rank=keys.index(true)+1 if true in keys else 0
    return [1./rank if 0<rank<=25 else 0.,float(rank==1),float(0<rank<=3),float(0<rank<=25),float(0<rank<=100)],rank

def bootstrap(values,groups):
    keys,inv,counts=np.unique(np.asarray(groups,dtype=str),return_inverse=True,return_counts=True)
    sums=np.zeros((len(keys),values.shape[1]),dtype=float);np.add.at(sums,inv,values)
    rng=np.random.default_rng(58058);samples=[]
    for _ in range(50):
        draw=rng.integers(len(keys),size=(100,len(keys)))
        samples.append(sums[draw].sum(axis=1)/counts[draw].sum(axis=1)[:,None])
    return np.quantile(np.concatenate(samples),[.025,.975],axis=0).T

def main():
    assert not (HERE/'RESULTS.json').exists()
    freeze=read(HERE/'PREDICTION_FREEZE.json');assert freeze['labels_read'] is False and freeze['queries']==512
    for name,h in freeze['files'].items():assert sha(HERE/'ranked'/name)==h,name
    labels_path=ROOT/'experiments/r10_r8_confirmation_0479_gpu/upload/labels.json'
    baseline_path=ROOT/'experiments/r53_catalogue_coverage/per_query.parquet'
    save(HERE/'ANSWER_JOIN_RECEIPT.json',dict(utc=utc(),prediction_freeze_sha256=sha(HERE/'PREDICTION_FREEZE.json'),
        labels_sha256=sha(labels_path),baseline_sha256=sha(baseline_path),cohort_previously_observed=True,sealed_reserves_opened=False))
    labels={x['molecule_id']:x for x in read(labels_path)};baseline=pd.read_parquet(baseline_path)
    values=np.zeros((len(ARMS),512,5),dtype=np.float64);ranks=np.zeros((len(ARMS),512),dtype=np.int32);groups=[];records=[]
    for qi,row in enumerate(baseline.itertuples()):
        prediction=read(HERE/'ranked'/f'q{qi:04d}.json');assert prediction['molecule_id']==row.molecule_id
        label=labels[row.molecule_id];assert label['key']==row.key;groups.append(label['scaffold'])
        for ai,arm in enumerate(ARMS):
            keys=[x['key'] for x in prediction['arms'][arm]];assert len(keys)==len(set(keys))
            values[ai,qi],ranks[ai,qi]=metrics(keys,label['key'])
        records.append(dict(molecule_id=row.molecule_id,historical_split=row.historical_split,key=row.key,scaffold=label['scaffold'],
            baseline_rank=int(row.baseline_rank),expanded_context_rank=int(row.expanded_pool_rank),primary_rank=int(ranks[0,qi]),
            new_top25_outside_public25=bool(values[0,qi,3] and row.baseline_rank==0),
            new_top25_outside_context=bool(values[0,qi,3] and row.expanded_pool_rank==0),
            new_top100_outside_context=bool(values[0,qi,4] and row.expanded_pool_rank==0),
            known_annotation_inconsistent=bool(row.truth_min_ppm>20)))
    base_ranks=baseline.baseline_rank.to_numpy(dtype=int)
    base_mrr=np.zeros(512,float);seen=base_ranks>0;base_mrr[seen]=1./base_ranks[seen]
    assert int((base_ranks==1).sum())==183 and int(seen.sum())==340
    controls=('acquisition','permuted','acquisition_mass16','permuted_mass16')
    deltas=np.column_stack([values[0,:,0]-values[ARMS.index(a),:,0] for a in controls])
    intervals=bootstrap(deltas,groups)
    comparisons={arm:dict(delta_mrr=float(deltas[:,i].mean()),ci95=intervals[i].tolist()) for i,arm in enumerate(controls)}
    added=int(sum(x['new_top25_outside_context'] for x in records))
    gates=dict(new_top25_outside_context_at_least5=bool(added>=5),
        **{f'primary_beats_{a}':bool(comparisons[a]['ci95'][0]>0) for a in controls})
    names=('mrr25','top1','top3','recall25','recall100')
    def summarize(mask):
        return {arm:dict(n=int(mask.sum()),**{name:float(values[ai,mask,j].mean()) for j,name in enumerate(names)},
            top1_count=int(values[ai,mask,1].sum()),top25_count=int(values[ai,mask,3].sum())) for ai,arm in enumerate(ARMS)}
    result=dict(status='FROZEN_OPEN_RETRIEVAL_SIGNAL' if all(gates.values()) else 'TWO_STAGE_RECOVERY_NOT_ESTABLISHED',utc=utc(),
        primary='fp_mass16',queries=512,metrics=summarize(np.ones(512,bool)),
        historical_splits={str(s):summarize(baseline.historical_split.to_numpy()==s) for s in sorted(baseline.historical_split.unique())},
        control_comparisons=comparisons,gates=gates,new_top25_outside_context=added,
        new_top25_outside_public25=int(sum(x['new_top25_outside_public25'] for x in records)),
        new_top100_outside_context=int(sum(x['new_top100_outside_context'] for x in records)),
        old_public25_hits_lost_by_standalone=int(np.sum(seen&(values[0,:,3]==0))),
        baseline_public0479_local=dict(mrr25=float(base_mrr.mean()),top1_count=183,top25_count=340,queries=512),
        known_leaderboard_score=.480,leaderboard_increment_measured=False,new_submission=False,sealed_reserves_opened=False,
        limits=['All R10 cases are previously observed development, not fresh confirmation','Orbitrap/unknown collision energy differs from test timsTOF',
            'R10 full public reference has recorded optional ICE/GL candidate-support degradation','Controls share proposals selected by primary coarse model',
            'Retrieval signal alone does not authorize a leaderboard submission or establish increment over full0.480'])
    pd.DataFrame(records).to_parquet(HERE/'per_query.parquet',index=False)
    np.savez_compressed(HERE/'evaluation_metrics.npz',values=values,ranks=ranks,groups=np.asarray(groups,dtype=str),names=np.asarray(ARMS,dtype=str))
    save(HERE/'RESULTS.json',result)
    print(__import__('json').dumps(dict(status=result['status'],primary=result['metrics']['fp_mass16'],added=added,gates=gates),indent=2),flush=True)

if __name__=='__main__':main()
