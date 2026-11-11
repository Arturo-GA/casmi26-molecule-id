"""Fixed component evaluation, explicitly not a full 0.480 pipeline metric."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from r48_common import *
sys.path.insert(0,str(HERE/'sources'))
from consensus import leader_safe_order
sys.path.insert(0,str(R46))
from panel import contrast,summary
import pandas as pd,pyarrow as pa
pa.set_cpu_count(1);pa.set_io_thread_count(1)

def metrics(order,keys,true):
    where=np.flatnonzero(keys[order]==true)
    if not len(where):return np.zeros(4)
    rank=int(where[0])+1
    return np.array([1/rank if rank<=25 else 0.,rank==1,rank<=3,rank<=25])

def main():
    assert not (HERE/'RESULTS.json').exists();start=time.monotonic();state('EVALUATING_PUBLIC_NEURAL_BLOCK',active_process=True,pid=os.getpid())
    pred=read(HERE/'PUBLIC_PREDICTION_FREEZE.json')
    for name,h in pred['files'].items():assert sha(HERE/'predictions'/name)==h
    z=loadz(HERE/'predictions/external_public_scores.npz');q=loadz(HERE/'inputs/external_queries.npz');gate=loadz(HERE/'cache/external_weights.npz')
    frame=pd.read_parquet(HERE/'inputs/external_candidates.parquet');labels={str(r['molecule_id']):r for r in read(e('r10_r8_confirmation_0479_gpu')/'upload/labels.json')}
    names=z['names'].tolist();n=len(z['query_ids']);assert n==512;all_scores=np.zeros((len(names),len(frame)))
    arrays={stage:np.zeros((len(names),n,4)) for stage in ('neural','custom')};orders={stage:np.empty((len(names),len(frame)),np.int32) for stage in arrays}
    groups=np.array([labels[mid]['scaffold'] for mid in z['query_ids']],dtype=str);valid_counts=np.bincount(q['query'],minlength=n)
    original_counts={str(mid):int((gate['query']==i).sum()) for i,mid in enumerate(gate['query_ids'])}
    eligible=np.array([2<=original_counts[str(mid)]<=6 and valid_counts[i]>=2 for i,mid in enumerate(z['query_ids'])])
    assert eligible.sum()>=100
    for qi,mid in enumerate(z['query_ids']):
        lo,hi=z['candidate_offsets'][qi:qi+2];raw=z['scores'][:,:,lo:hi];std=np.maximum(raw.std(2,ddof=0,keepdims=True),1e-6)
        combined=((raw-raw.mean(2,keepdims=True))/std).mean(0);all_scores[:,lo:hi]=combined
        keys=frame.metric_key.iloc[lo:hi].to_numpy();truth=labels[str(mid)]['key'];active=bool(frame.processed.iloc[lo]) and bool(frame.neural_ok.iloc[lo:hi].all())
        for wi,name in enumerate(names):
            for stage,order in [('neural',np.argsort(-combined[wi],kind='stable')),('custom',leader_safe_order(combined[wi],.25,.75,3.))]:
                if not active:order=np.arange(hi-lo)
                arrays[stage][wi,qi]=metrics(order,keys,truth);orders[stage][wi,lo:hi]=order
    np.savez_compressed(HERE/'evaluation/component_metrics.npz',**arrays,names=np.array(names),groups=groups,eligible=eligible)
    np.savez_compressed(HERE/'evaluation/component_orders.npz',**orders,ensemble_scores=all_scores,names=np.array(names),offsets=z['candidate_offsets'])
    u=names.index('uniform');c=names.index('context');reports={}
    for stage,value in arrays.items():
        reports[stage]={name:dict(all=summary(value[i]),eligible=summary(value[i,eligible])) for i,name in enumerate(names)}
    contrasts={stage:dict(all=contrast(value[c],value[u],groups),eligible=contrast(value[c,eligible],value[u,eligible],groups[eligible])) for stage,value in arrays.items()}
    neural=arrays['neural'];shuffle=neural[[names.index(f'shuffle_{i}') for i in range(5)]].mean(0)
    contrasts['context_vs_shuffled_eligible']=contrast(neural[c,eligible],shuffle[eligible],groups[eligible])
    for control in ('per_view','metadata'):contrasts['context_vs_'+control+'_eligible']=contrast(neural[c,eligible],neural[names.index(control),eligible],groups[eligible])
    primary=contrasts['neural']['eligible']['mrr25'];controls=contrasts['context_vs_shuffled_eligible']['mrr25']
    seeds={str(seed):float((neural[names.index(f'context_{seed}'),eligible,0]-neural[u,eligible,0]).mean()) for seed in (420,421,422)}
    guards=dict(top1=bool((neural[c,eligible,1]-neural[u,eligible,1]).mean()>=-.01),all_seeds_nonnegative=all(v>=0 for v in seeds.values()),
        correct_assignment=bool(controls['ci95'][0]>0),custom_all_nonnegative=bool(contrasts['custom']['all']['mrr25']['delta']>=0))
    passed=bool(primary['delta']>=.005 and primary['ci95'][0]>0 and all(guards.values()))
    result=dict(utc=utc(),status='PUBLIC_NEURAL_RELIABILITY_TRANSFER_COMPONENT_SIGNAL' if passed else 'PUBLIC_NEURAL_RELIABILITY_TRANSFER_NOT_ESTABLISHED',
        gate_passed=passed,queries=n,eligible_queries=int(eligible.sum()),reports=reports,contrasts=contrasts,context_seed_deltas=seeds,guards=guards,
        seconds=time.monotonic()-start,sealed_read=False,whole_0480_stack_executed=False,leaderboard_improvement_proven=False,
        data_scope='Previously observed external R10, Orbitrap/CE-unknown; actual frozen open-retrieval candidates; no gold injection.',
        comparison_scope='Two exact public0.480 neural models and published CUSTOM consensus only; physical/docprior/dedup/fill not executed.',
        next_action='PLAN_FULL_STACK_TIMSTOF_PILOT_WITH_EXPOSURE_AUDIT' if passed else 'REVIEW_DOMAIN_AND_CONTROL_FINDINGS_BEFORE_TIMSTOF_FULL_STACK;NO_REWEIGHTING_ON_R10')
    save(HERE/'RESULTS.json',result);state('COMPLETE_PENDING_COMPONENT_AUDIT',active_process=False,pid=None,scientific_status=result['status']);log('PUBLIC_COMPONENT_EVALUATED',status=result['status'],primary=primary,guards=guards)

if __name__=='__main__':main()
