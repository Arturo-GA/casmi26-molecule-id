"""Join observed development truth only after frozen public predictions."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from r49_common import *
sys.path.insert(0,str(R46))
from panel import metric,summary,contrast
import pandas as pd,pyarrow as pa
pa.set_cpu_count(1);pa.set_io_thread_count(1)

def main():
    assert (HERE/'PREDICTION_FREEZE.json').exists() and not (HERE/'RESULTS.json').exists();start=time.monotonic();state('EVALUATING_LOCKED_PREDICTIONS',active_process=True,pid=os.getpid())
    p=loadz(HERE/'predictions/public_scores.npz');roster=pd.read_parquet(HERE/'inputs/evaluation_roster.parquet');candidates=pd.read_parquet(HERE/'inputs/candidates.parquet');names=p['names'].tolist();model_names=p['model_names'].tolist()+['exposed_ensemble'];uniform=names.index('uniform');context=names.index('context');shuffles=[names.index(f'shuffle_{i}') for i in range(5)]
    scores=np.empty((4,len(names),len(candidates)));scores[:3]=p['scores']
    for q in range(len(roster)):
        lo,hi=p['candidate_offsets'][q:q+2];x=p['scores'][1:3,:,lo:hi];z=(x-x.mean(-1,keepdims=True))/np.maximum(x.std(-1,keepdims=True),1e-6);scores[3,:,lo:hi]=z.mean(0)
    metrics=np.empty((4,len(names),len(roster),4));has_truth=[];pool_sizes=[];canonical_collisions=[]
    for q,row in enumerate(roster.itertuples(index=False)):
        lo,hi=p['candidate_offsets'][q:q+2];keys,inv=np.unique(candidates.key.iloc[lo:hi].astype(str).to_numpy(),return_inverse=True);truth=np.flatnonzero(keys==row.key);truth=int(truth[0]) if len(truth) else -1;has_truth.append(truth>=0);pool_sizes.append(len(keys));canonical_collisions.append(hi-lo-len(keys))
        for mi in range(4):
            for wi in range(len(names)):
                values=np.full(len(keys),-np.inf);np.maximum.at(values,inv,scores[mi,wi,lo:hi]);metrics[mi,wi,q]=metric(values,truth)
    groups=roster.scaffold_group.astype(str).to_numpy();reports={model:{name:summary(metrics[mi,wi]) for wi,name in enumerate(names)} for mi,model in enumerate(model_names)}
    contrasts={model:contrast(metrics[mi,context],metrics[mi,uniform],groups) for mi,model in enumerate(model_names)}
    correct=contrast(metrics[0,context],metrics[0,shuffles].mean(0),groups);seeds={str(seed):contrast(metrics[0,names.index(f'context_{seed}')],metrics[0,uniform],groups) for seed in (420,421,422)}
    primary=contrasts['heldout'];guards=dict(mrr_effect=primary['mrr25']['delta']>=.005,mrr_lower_positive=primary['mrr25']['ci95'][0]>0,top1=primary['top1']['delta']>=-.01,recall25=primary['recall25']['delta']>=-.005,all_seeds_nonnegative=all(v['mrr25']['delta']>=0 for v in seeds.values()),correct_assignment=correct['mrr25']['ci95'][0]>0,not_saturated=reports['heldout']['uniform']['mrr25']<.95,pool_coverage=float(np.mean(has_truth))>=.6)
    passed=all(guards.values());status='FROZEN_RELIABILITY_TRANSFERS_TO_HELDOUT_TIMSTOF_COMPONENT' if passed else 'FROZEN_RELIABILITY_TIMSTOF_COMPONENT_NOT_ESTABLISHED'
    np.savez_compressed(HERE/'evaluation/metrics.npz',metrics=metrics,names=np.array(names),model_names=np.array(model_names),groups=groups,has_truth=np.array(has_truth),pool_sizes=np.array(pool_sizes))
    result=dict(utc=utc(),status=status,gate_passed=passed,queries=len(roster),scaffolds=len(set(groups)),rare_queries=int(roster.rare.sum()),candidate_pool=dict(truth_present=int(sum(has_truth)),recall_possible=float(np.mean(has_truth)),median_identities=float(np.median(pool_sizes)),alias_representations_collapsed=int(sum(canonical_collisions))),reports=reports,contrasts=contrasts,correct_assignment=correct,context_seed_contrasts=seeds,guards=guards,seconds=time.monotonic()-start,
        limitations=['Previously observed outer development; not an untouched confirmation','R33 pretraining selected on this development upstream','Sanpier retained model identity held out and excluded checkpoint selection, not scaffold held out','Refit and long weights were trained on these identities; exposed secondary comparisons only','Train+COCONUT existing open pools, not public full0.480 retrieval and no PubChem','No rare-atom identities in eligible panel; no rare generalization claim','R32 inherited true-mass precursor quality filter','No library, FPNet, physical/doc priors or whole0.480 pipeline executed'],
        sealed_read=False,competition_submission=False,next_action='PLAN_FULL_STACK_TRANSFER_WITH_EXPOSURE_AUDIT' if passed else 'REJECT_UNIVERSAL_R46_WEIGHT_TRANSFER;DESIGN_TARGET_SCORER_RELIABILITY_TRAINING_WITH_UNIFORM_RIVAL')
    save(HERE/'RESULTS.json',result);state('RESULTS_PENDING_AUDIT',active_process=False,pid=None,scientific_status=status);log('RESULTS',status=status,primary=primary,guards=guards)

if __name__=='__main__':main()
