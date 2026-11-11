import sys,subprocess,msvcrt,traceback
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from r47_common import *
lock=(HERE/'run.lock').open('a+b');lock.seek(0)
if not lock.read(1):lock.write(b'0');lock.flush()
lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
try:
    assert not (HERE/'prepared.json').exists()
    for script,exe in [('prepare.py',CPU),('infer.py',GPU),('evaluate.py',CPU),('audit.py',GPU)]:
        subprocess.run([str(exe),'-I','-B',str(HERE/script)],cwd=ROOT,check=True,creationflags=subprocess.CREATE_NO_WINDOW)
    result=read(HERE/'RESULTS.json');assert read(HERE/'COMPLETED_REVIEW.json')['status']=='AUDIT_PASSED'
    path=ROOT/'experiments/research_cycle_20261104.json';cycle=read(path);cycle.update(updated_utc=utc(),active_process=False,next_action=result['next_action'])
    for exp in cycle['experiments']:
        if exp['id']=='R47':exp.update(stage='COMPLETE_AUDITED',scientific_status=result['status'])
    save(path,cycle)
    with (ROOT/'experiments/STATUS.txt').open('a',encoding='utf8') as f:f.write('\n\n'+utc()+' R47 '+result['status']+'; same frozenR46models on4096observed outer; no fitting/reserves/submission. Next:'+result['next_action']+'\n')
except BaseException as ex:
    state('ERROR_NO_AUTOMATIC_RETRY',active_process=False,pid=None,error=repr(ex),traceback=traceback.format_exc())
    path=ROOT/'experiments/research_cycle_20261104.json';cycle=read(path);cycle.update(updated_utc=utc(),active_process=False,next_action='Inspect R47 technical failure, preserve completed phases, no blind retry.')
    for exp in cycle['experiments']:
        if exp['id']=='R47':exp['stage']='ERROR_NEEDS_INSPECTION'
    save(path,cycle);raise
finally:
    lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_UNLCK,1);lock.close()
