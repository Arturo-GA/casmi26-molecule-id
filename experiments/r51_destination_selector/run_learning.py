"""Single coordinator waits for the already launched preparation, then chains phases."""
import sys,subprocess,traceback,msvcrt
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from r51_common import *
lock=(HERE/'learning.lock').open('a+b');lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
def call(script,exe):
    disk()
    with (HERE/('phase_'+script[:-3]+'.log')).open('wb') as output:subprocess.run([str(exe),'-I','-B',str(HERE/script)],cwd=ROOT,check=True,creationflags=subprocess.CREATE_NO_WINDOW,stdout=output,stderr=subprocess.STDOUT,env=dict(os.environ,PYTHONIOENCODING='utf-8',PYTHONUNBUFFERED='1'))
try:
    assert not (HERE/'PUBLIC_CACHE_READY.json').exists() and not (HERE/'TRAINING_COMPLETE.json').exists();assert (HERE/'prepare_receipt.json').exists();deadline=time.monotonic()+7200
    while not (HERE/'PREPARED.json').exists():
        s=read(HERE/'state.json');assert 'ERROR' not in s['stage'],s;assert time.monotonic()<deadline,'Preparation deadline exceeded; inspect instead of retry';time.sleep(2)
    for script,exe in [('cache_public.py',GPU),('make_training_cache.py',CPU),('preflight.py',GPU),('freeze_training.py',CPU),('train.py',GPU),('evaluate_B.py',GPU),('audit_B.py',CPU)]:call(script,exe)
    b=read(HERE/'B_RESULTS.json');assert read(HERE/'B_REVIEW.json')['status']=='AUDIT_PASSED'
    if b['screen_passed']:
        call('outer_weights.py',GPU);call('outer_evaluate.py',CPU)
    else:
        result=dict(utc=utc(),status='DESTINATION_SELECTOR_B_SCREEN_FAILED',gate_passed=False,outer_evaluated=False,B_result_sha256=sha(HERE/'B_RESULTS.json'),primary=b['primary'],guards=b['guards'],selections_frozen=True,sealed_read=False,competition_submission=False,next_action='REVIEW_FAILED_TARGET_OBJECTIVE;NO_OUTER_GATE_RETEST_OR_WEIGHT_GRID')
        save(HERE/'RESULTS.json',result);save(HERE/'COMPLETED_REVIEW.json',dict(utc=utc(),status='AUDIT_PASSED',result_sha256=sha(HERE/'RESULTS.json'),B_review_sha256=sha(HERE/'B_REVIEW.json'),outer_skipped=True,sealed_read=False));state('COMPLETE_AUDITED',active_process=False,pid=None,scientific_status=result['status'])
    result=read(HERE/'RESULTS.json');cpath=ROOT/'experiments/research_cycle_20261104.json';c=read(cpath);assert c['current_experiment']=='R51';c.update(updated_utc=utc(),active_process=False,next_action=result['next_action'])
    for exp in c['experiments']:
        if exp['id']=='R51':exp.update(stage='COMPLETE_AUDITED',scientific_status=result['status'])
    save(cpath,c)
    with (ROOT/'experiments/STATUS.txt').open('a',encoding='utf8') as f:f.write('\n\n'+utc()+' R51 '+result['status']+'; matched public/own/metadata/shuffled objectives,selectedAonly,screenBaudited;outer_evaluated='+str(result['outer_evaluated'])+'. No full0.480claim/submission/reserve. Next:'+result['next_action']+'\n')
except BaseException as ex:
    state('LEARNING_ERROR_NEEDS_INSPECTION',active_process=False,pid=None,error=repr(ex),traceback=traceback.format_exc());cpath=ROOT/'experiments/research_cycle_20261104.json';c=read(cpath);c.update(updated_utc=utc(),active_process=False,next_action='Inspect R51 explicit phase log and completed artifacts; no blind repeat or automatic retry')
    for exp in c['experiments']:
        if exp['id']=='R51':exp['stage']='ERROR_NEEDS_INSPECTION'
    save(cpath,c);raise
finally:
    lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_UNLCK,1);lock.close()
