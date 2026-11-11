"""Paired observed-development evaluation after the integration freeze."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
import pandas as pd,pyarrow as pa
pa.set_cpu_count(1);pa.set_io_thread_count(1)

def main():
    assert not (HERE/'RESULTS.json').exists()
    freeze=read(HERE/'PREDICTION_FREEZE.json');assert freeze['labels_read'] is False
    assert sha(HERE/'predictions/rankings.json')==freeze['rankings_sha256']
    label_path=R10/'upload/labels.json';baseline_path=ROOT/'experiments/r53_catalogue_coverage/per_query.parquet'
    save(HERE/'ANSWER_JOIN_RECEIPT.json',dict(utc=utc(),labels_sha256=sha(label_path),baseline_sha256=sha(baseline_path),
        prediction_freeze_sha256=sha(HERE/'PREDICTION_FREEZE.json'),observed_development_only=True))
    labels={v['molecule_id']:v for v in read(label_path)}
    baseline=pd.read_parquet(baseline_path);panels=read(HERE/'inputs/panels.json');predictions=read(HERE/'predictions/rankings.json')
    names=('original',)+ARMS;values=np.zeros((len(names),512,4));ranks=np.zeros((len(names),512),int);groups=[];records=[]
    for qi,(panel,pred,row) in enumerate(zip(panels,predictions,baseline.itertuples())):
        assert panel['molecule_id']==pred['molecule_id']==row.molecule_id
        label=labels[row.molecule_id];groups.append(label['scaffold']);truth=label['key']
        for ai,name in enumerate(names):
            ids=list(range(25)) if name=='original' else pred['arms'][name]
            keys=[panel['candidates'][idx]['key'] for idx in ids]
            assert len(keys)==len(set(keys))==25 and ids[0]==0
            rank=keys.index(truth)+1 if truth in keys else 0;ranks[ai,qi]=rank
            values[ai,qi]=[1/rank if rank else 0.,float(rank==1),float(0<rank<=3),float(rank>0)]
        assert ranks[0,qi]==row.baseline_rank
        poolkeys={panel['candidates'][j]['key'] for j in panel['arms']['B1']}
        records.append(dict(molecule_id=row.molecule_id,key=truth,scaffold=label['scaffold'],outside_context=bool(row.expanded_pool_rank==0),
            original_rank=int(ranks[0,qi]),B1_rank=int(ranks[2,qi]),B1_pool_contains_answer=bool(truth in poolkeys),
            new_beyond_context=bool(row.expanded_pool_rank==0 and ranks[2,qi]>0),protected=bool(panel['protected'])))
    assert int((ranks[0]==1).sum())==183 and int((ranks[0]>0).sum())==340
    others=('original','C0','Cmass','Cperm');deltas=np.column_stack([values[2,:,0]-values[names.index(v),:,0] for v in others])
    ci=bootstrap(deltas,groups)
    comparisons={name:dict(delta_mrr=float(deltas[:,i].mean()),ci95=ci[i].tolist()) for i,name in enumerate(others)}
    new=int(sum(v['new_beyond_context'] for v in records))
    gates={f'B1_beats_{name}':bool(ci[i,0]>0) for i,name in enumerate(others)}
    gates.update(new_outside_context_at_least3=bool(new>=3),all_original_leaders_kept=bool(np.all(values[:,:,1]==values[0,:,1])))
    metrics={name:dict(mrr25=float(values[i,:,0].mean()),top1_count=int(values[i,:,1].sum()),top3_count=int(values[i,:,2].sum()),
        top25_count=int(values[i,:,3].sum()),new_vs_original=int(((ranks[0]==0)&(ranks[i]>0)).sum()),
        lost_original_hits=int(((ranks[0]>0)&(ranks[i]==0)).sum())) for i,name in enumerate(names)}
    result=dict(status='STRONG_COMPONENT_RETRIEVAL_INCREMENT' if all(gates.values()) else 'STRONG_COMPONENT_INCREMENT_NOT_ESTABLISHED',
        utc=utc(),queries=512,primary='B1',metrics=metrics,comparisons=comparisons,gates=gates,new_outside_context=new,
        whole_0480_stack_executed=False,leaderboard_increment_measured=False,sealed_reserves_opened=False,new_submission=False,
        limits=['R10 observed Orbitrap/unknownCE development, not fresh confirmation','Reference final0.479 has recorded optional-simulator degradation',
            'Fixed public two-scorer block plus newly specified leader-locked tail RRF, not an exact full0.480 rerun',
            'Controls share the coarse pool selected in R58; all new prefix sizes100'])
    pd.DataFrame(records).to_parquet(HERE/'per_query.parquet',index=False)
    np.savez_compressed(HERE/'evaluation_metrics.npz',values=values,ranks=ranks,names=np.asarray(names,dtype=str),groups=np.asarray(groups,dtype=str))
    save(HERE/'RESULTS.json',result);print(__import__('json').dumps(result,indent=2),flush=True)

if __name__=='__main__':main()
