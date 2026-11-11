import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from r48_common import *
import pandas as pd,pyarrow as pa
pa.set_cpu_count(1);pa.set_io_thread_count(1)

def main():
    assert not (HERE/'COMPLETED_REVIEW.json').exists();start=time.monotonic()
    pins=read(HERE/'PUBLIC_RUN_FREEZE.json')['files']
    for p,h in pins.items():assert sha(ROOT/p)==h,p
    pred=read(HERE/'PUBLIC_PREDICTION_FREEZE.json')
    for p,h in pred['files'].items():assert sha(HERE/'predictions'/p)==h
    scores=loadz(HERE/'predictions/external_public_scores.npz');data=loadz(HERE/'inputs/external_queries.npz');gate=loadz(HERE/'cache/external_weights.npz')
    frame=pd.read_parquet(HERE/'inputs/external_candidates.parquet');lookup={(str(gate['query_ids'][q]),str(sid)):i for i,(q,sid) in enumerate(zip(gate['query'],gate['spectrum_ids']))}
    maxerr=0.;recomputed=0
    for qi,mid in enumerate(scores['query_ids']):
        rows=np.flatnonzero(data['query']==qi);cl,ch=scores['candidate_offsets'][qi:qi+2];lo,hi=scores['spectrum_offsets'][qi:qi+2]
        for mi in range(2):
            raw=scores['per_spectrum'][mi,lo:hi].reshape(len(rows),ch-cl)
            for wi,name in enumerate(scores['names']):
                w=np.ones(len(rows),float) if name=='uniform' else gate[str(name)][[lookup[(str(mid),str(data['spectrum_ids'][r]))] for r in rows]].astype(float)
                w/=w.sum();actual=w@raw.astype(float);err=float(abs(actual-scores['scores'][mi,wi,cl:ch]).max());maxerr=max(maxerr,err);assert err<1e-10;recomputed+=1
    metrics=loadz(HERE/'evaluation/component_metrics.npz');orders=loadz(HERE/'evaluation/component_orders.npz');labels={str(r['molecule_id']):r for r in read(e('r10_r8_confirmation_0479_gpu')/'upload/labels.json')};checked=0
    for stage in ('neural','custom'):
        for qi,mid in enumerate(scores['query_ids']):
            lo,hi=orders['offsets'][qi:qi+2];keys=frame.metric_key.iloc[lo:hi].to_numpy();truth=labels[str(mid)]['key']
            for wi,name in enumerate(scores['names']):
                order=orders[stage][wi,lo:hi];np.testing.assert_array_equal(np.sort(order),np.arange(hi-lo))
                where=np.flatnonzero(keys[order]==truth);expected=np.zeros(4)
                if len(where):
                    rank=int(where[0])+1;expected=np.array([1/rank if rank<=25 else 0,rank==1,rank<=3,rank<=25])
                np.testing.assert_array_equal(expected,metrics[stage][wi,qi]);checked+=1
    result=read(HERE/'RESULTS.json');report=dict(utc=utc(),status='AUDIT_PASSED',scientific_status=result['status'],pinned_files_verified=len(pins),
        weighted_candidate_vectors_recomputed=recomputed,weighted_score_max_error=maxerr,rankings_reconstructed=checked,uniform_public_replay=pred['uniform_score_replay_errors'],
        seconds=time.monotonic()-start,sealed_read=False,whole_0480_stack_executed=False,result_sha256=sha(HERE/'RESULTS.json'))
    save(HERE/'COMPLETED_REVIEW.json',report)
    lines=['R48 '+result['status'],'Only public neural block+CUSTOM, not whole0.480. Observed R10external, Orbitrap/CEunknown.','eligible='+str(result['eligible_queries'])]
    for stage in ('neural','custom'):
        for name in ('uniform','context','per_view','metadata'):lines.append(stage+' '+name+': '+str(result['reports'][stage][name]))
    lines += ['Primary: '+str(result['contrasts']['neural']['eligible']),'CUSTOM all: '+str(result['contrasts']['custom']['all']),
        'Correct assignment: '+str(result['contrasts']['context_vs_shuffled_eligible']),'Guards: '+str(result['guards']),result['next_action']]
    (HERE/'REVIEWED_RESULTS.txt').write_text('\n'.join(lines)+'\n',encoding='utf8')
    state('COMPLETE_AUDITED_COMPONENT',active_process=False,pid=None,scientific_status=result['status']);log('COMPONENT_AUDIT_COMPLETE',**report)

if __name__=='__main__':main()
