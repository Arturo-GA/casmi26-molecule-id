"""Single local coordinator after completed remote coarse output; no remote actions."""
import os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[name]='1'
import sys,subprocess,traceback
from pathlib import Path
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
from r58_local import ROOT,read,save,sha,utc,disk,verify_remote,state

def main():
    assert not (HERE/'LOCAL_LAUNCH_RECEIPT.json').exists(),'Do not duplicate or blindly restart the local coordinator'
    assert not (HERE/'RESULTS.json').exists()
    verify_remote();disk()
    paths=[HERE/x for x in ('PROTOCOL.txt','SECOND_STAGE_IMPLEMENTATION.txt','r58_local.py','evaluate.py','audit.py','run_local.py')]
    paths += [ROOT/'tools/metric_key.py',ROOT/'experiments/r35_open_retrieval/catalogue/representations.parquet',
        ROOT/'experiments/r10_r8_confirmation_0479_gpu/post_run_candidate_keys.json',HERE/'upload/query_logits.npz',HERE/'upload/queries.json',HERE/'output/COARSE_COMPLETE.json']
    save(HERE/'LOCAL_INPUT_FREEZE.json',dict(utc=utc(),files={str(p.relative_to(ROOT)).replace('\\','/'):sha(p) for p in paths},answer_access_before_prediction_freeze=False))
    save(HERE/'LOCAL_LAUNCH_RECEIPT.json',dict(utc=utc(),pid=os.getpid(),interpreter=sys.executable,cpu_threads=1,gpu=False,free_disk_gib=disk(),remote_complete=True))
    cycle_path=ROOT/'experiments/research_cycle_20261104.json';cycle=read(cycle_path)
    cycle.update(active_process=True,updated_utc=utc(),next_action='R58_SINGLE_LOCAL_COORDINATOR_FEATURES_SCORES_RANK_EVALUATE_AUDIT')
    for x in cycle['experiments']:
        if x['id']=='R58':x['stage']='LOCAL_CONTINUATION_RUNNING'
    save(cycle_path,cycle)
    steps=[('r58_local.py','features'),('r58_local.py','score'),('r58_local.py','rank'),('evaluate.py',),('audit.py',)]
    for args in steps:
        state('LOCAL_'+args[-1].upper().replace('.PY',''),active_process=True,remote=False,remote_status='COMPLETE')
        subprocess.run([sys.executable,'-I','-B',str(HERE/args[0]),*args[1:]],check=True,cwd=ROOT)
    result=read(HERE/'RESULTS.json');review=read(HERE/'COMPLETED_REVIEW.json');assert review['status']=='PASS'
    status='COMPLETE_AUDITED';state(status,active_process=False,scientific_status=result['status'],completed_utc=utc())
    cycle=read(cycle_path);cycle.update(active_process=False,updated_utc=utc(),
        next_action='R59_MATCHED_STRONG_BASE_INTEGRATION_OF_FROZEN_RETRIEVAL' if result['status']=='FROZEN_OPEN_RETRIEVAL_SIGNAL' else 'REVIEW_COARSE_VS_FINE_FAILURE_BEFORE_ADAPTED_FINGERPRINT_TRAINING')
    for x in cycle['experiments']:
        if x['id']=='R58':x.update(stage=status,scientific_status=result['status'])
    save(cycle_path,cycle)
    with (ROOT/'experiments/STATUS.txt').open('a',encoding='utf8') as f:f.write('\n\n'+utc()+' R58 '+result['status']+';exactTop25newoutsidecontext='+str(result['new_top25_outside_context'])+'.5120rankings/provenanceaudited;notfull0.480increment. NoLBsubmission/reserve. Next:'+cycle['next_action']+'\n')

if __name__=='__main__':
    try:main()
    except Exception:
        state('LOCAL_FAILED',active_process=False,error=traceback.format_exc())
        raise
