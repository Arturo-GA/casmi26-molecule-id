"""Single documented continuation after preparation's duplicate-utc logging error."""
import sys,subprocess,msvcrt,traceback
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from r47_common import *
lock=(HERE/'run.lock').open('a+b');lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
try:
    assert (HERE/'LOGGING_FIX.json').exists() and (HERE/'prepared.json').exists()
    assert not (HERE/'prediction_freeze.json').exists() and not (HERE/'RESULTS.json').exists()
    for p,h in read(HERE/'INPUT_FREEZE.json')['files'].items():assert sha(ROOT/p)==h,p
    for script,exe in [('infer.py',GPU),('evaluate.py',CPU),('audit.py',GPU)]:
        subprocess.run([str(exe),'-I','-B',str(HERE/script)],cwd=ROOT,check=True,creationflags=subprocess.CREATE_NO_WINDOW)
    result=read(HERE/'RESULTS.json');assert read(HERE/'COMPLETED_REVIEW.json')['status']=='AUDIT_PASSED'
    path=ROOT/'experiments/research_cycle_20261104.json';cycle=read(path);cycle.update(updated_utc=utc(),active_process=False,next_action=result['next_action'])
    for exp in cycle['experiments']:
        if exp['id']=='R47':exp.update(stage='COMPLETE_AUDITED',scientific_status=result['status'])
    save(path,cycle)
    with (ROOT/'experiments/STATUS.txt').open('a',encoding='utf8') as f:f.write('\n\n'+utc()+' R47 '+result['status']+'; prepared data reused after final preparation-log duplicateutc fix; frozen9models on observed outer4096,no fitting/reserves/submission. Next:'+result['next_action']+'\n')
except BaseException as ex:
    state('CONTINUATION_ERROR_NO_AUTOMATIC_RETRY',active_process=False,pid=None,error=repr(ex),traceback=traceback.format_exc())
    path=ROOT/'experiments/research_cycle_20261104.json';cycle=read(path);cycle.update(updated_utc=utc(),active_process=False,next_action='Inspect R47 continuation error; preserve files; no blind retry.')
    for exp in cycle['experiments']:
        if exp['id']=='R47':exp['stage']='ERROR_NEEDS_INSPECTION'
    save(path,cycle);raise
finally:
    lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_UNLCK,1);lock.close()
