import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from r51_common import *
sys.path.insert(0,str(R46));from panel import metric,summary,contrast
sys.path.insert(0,str(R49));from audit import independent_metric
import pandas as pd,pyarrow as pa
pa.set_cpu_count(1);pa.set_io_thread_count(1)

def main():
    assert not (HERE/'RESULTS.json').exists();start=time.monotonic();freeze=read(HERE/'OUTER_PREDICTION_FREEZE.json');assert sha(HERE/'evaluation/outer_weights.npz')==freeze['sha256']
    for p,h in freeze['files'].items():assert sha(ROOT/p)==h,p
    weights=loadz(HERE/'evaluation/outer_weights.npz');names=list(weights);p=loadz(R49/'predictions/public_scores.npz');a=loadz(R49/'inputs/queries.npz');c=pd.read_parquet(R49/'inputs/candidates.parquet');roster=pd.read_parquet(R49/'inputs/evaluation_roster.parquet');metrics=np.empty((4,len(names),len(roster),4));checked=0
    for q,row in enumerate(roster.itertuples(index=False)):
        vl,vh=a['view_offsets'][q:q+2];cl,ch=a['candidate_offsets'][q:q+2];sl,sh=p['spectrum_offsets'][q:q+2];raw=p['per_spectrum'][:,sl:sh].reshape(3,vh-vl,ch-cl);keys,inv=np.unique(c.key.iloc[cl:ch].to_numpy(dtype=str),return_inverse=True);hit=np.flatnonzero(keys==row.key);truth=int(hit[0]) if len(hit) else -1
        for wi,name in enumerate(names):
            w=weights[name][q,:vh-vl].astype(float);w/=w.sum();scores=(raw*w[None,:,None]).sum(1);x=scores[1:3];ensemble=((x-x.mean(1,keepdims=True))/np.maximum(x.std(1,keepdims=True),1e-6)).mean(0)
            for mi,s in enumerate([*scores,ensemble]):
                grouped=np.full(len(keys),-np.inf);np.maximum.at(grouped,inv,s);m=metric(grouped,truth);np.testing.assert_allclose(m,independent_metric(grouped,truth),atol=1e-12,rtol=0);metrics[mi,wi,q]=m;checked+=1
    model_names=['heldout','refit','long','exposed_ensemble'];groups=roster.scaffold_group.to_numpy(dtype=str);reports={model:{name:summary(metrics[mi,wi]) for wi,name in enumerate(names)} for mi,model in enumerate(model_names)};old=read(R49/'RESULTS.json')
    for model in model_names:
        for k in ('mrr25','top1','top3','recall25'):assert abs(reports[model]['uniform'][k]-old['reports'][model]['uniform'][k])<1e-12
    ui=names.index('uniform');pi=names.index('public_context');delta={model:contrast(metrics[mi,pi],metrics[mi,ui],groups) for mi,model in enumerate(model_names)};primary=delta['heldout'];controls={n:contrast(metrics[0,pi],metrics[0,names.index(n)],groups) for n in ('own_context','metadata_public','shuffled_public')};shuffled=contrast(metrics[0,pi],np.mean([metrics[0,names.index(f'shuffle_{k}')] for k in range(5)],0),groups);seeds={str(s):contrast(metrics[0,names.index(f'public_context_{s}')],metrics[0,ui],groups) for s in (510,511,512)}
    guards=dict(mrr_effect=primary['mrr25']['delta']>=.005,mrr_lower_positive=primary['mrr25']['ci95'][0]>0,top1=primary['top1']['delta']>=-.01,recall25=primary['recall25']['delta']>=-.005,all_seeds_nonnegative=all(v['mrr25']['delta']>=0 for v in seeds.values()),own_objective_not_better=controls['own_context']['mrr25']['delta']>=0,shuffled_supervision_not_better=controls['shuffled_public']['mrr25']['delta']>=0,correct_assignment=shuffled['mrr25']['ci95'][0]>0,exposed_ensemble_not_harmed=delta['exposed_ensemble']['mrr25']['delta']>=0)
    passed=all(guards.values());status='DESTINATION_SELECTOR_PASSES_OBSERVED_OUTER_COMPONENT' if passed else 'DESTINATION_SELECTOR_OUTER_COMPONENT_NOT_ESTABLISHED';result=dict(utc=utc(),status=status,gate_passed=passed,outer_evaluated=True,queries=len(roster),reports=reports,contrasts=delta,control_contrasts=controls,correct_assignment=shuffled,seed_contrasts=seeds,guards=guards,seconds=time.monotonic()-start,observed_development=True,whole_0480_stack=False,sealed_read=False,competition_submission=False,next_action='PLAN_FULL_STACK_WITH_EXPOSURE_AUDIT' if passed else 'REVIEW_FAILED_DESTINATION_OBJECTIVE_AND_SELECT_DISTINCT_HYPOTHESIS')
    np.savez_compressed(HERE/'evaluation/outer_metrics.npz',metrics=metrics,names=np.array(names,dtype=str),groups=groups,model_names=np.array(model_names,dtype=str));save(HERE/'RESULTS.json',result);save(HERE/'COMPLETED_REVIEW.json',dict(utc=utc(),status='AUDIT_PASSED',outer_rankings_independent_metric_checks=checked,uniform_query_model_replays=4*len(roster),result_sha256=sha(HERE/'RESULTS.json'),B_review_sha256=sha(HERE/'B_REVIEW.json'),frozen_prediction_sha256=freeze['sha256'],selections_unchanged=True,sealed_read=False));state('COMPLETE_AUDITED',active_process=False,pid=None,scientific_status=status);log('OUTER_RESULT',status=status,primary=primary,guards=guards)

if __name__=='__main__':main()
