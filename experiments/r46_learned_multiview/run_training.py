import sys,subprocess,msvcrt,traceback
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
lock=(HERE/'training.lock').open('a+b');lock.seek(0)
if not lock.read(1):lock.write(b'0');lock.flush()
lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
try:
    assert not (HERE/'TRAINING_COMPLETE.json').exists()
    p=ROOT/'experiments/research_cycle_20261104.json';c=read(p)
    c.update(updated_utc=utc(),active_process=True,current_experiment='R46',next_action='One R46 training runner: selectors then locked B then audit. Do not duplicate.')
    for exp in c['experiments']:
        if exp['id']=='R46':exp['stage']='TRAINING_SELECTORS'
    save(p,c)
    for script in ('train.py','evaluate_locked.py','audit.py'):
        subprocess.run([str(GPU),'-I','-B',str(HERE/script)],cwd=ROOT,check=True,creationflags=subprocess.CREATE_NO_WINDOW)
    result=read(HERE/'RESULTS.json');review=read(HERE/'COMPLETED_REVIEW.json')
    c=read(p);c.update(updated_utc=utc(),active_process=False,next_action=result['next_action'])
    for exp in c['experiments']:
        if exp['id']=='R46':exp.update(stage='COMPLETE_AUDITED',scientific_status=result['status'])
    save(p,c)
    with (ROOT/'experiments/STATUS.txt').open('a',encoding='utf8') as f:
        f.write('\n\n'+utc()+' R46 '+result['status']+'; winner '+str(result['winner'])+'. No public0.480 transfer yet; reserves closed. Next: '+result['next_action']+'\n')
except BaseException as ex:
    state('TRAINING_ERROR_NO_AUTOMATIC_RETRY',active_process=False,pid=None,error=repr(ex),traceback=traceback.format_exc())
    p=ROOT/'experiments/research_cycle_20261104.json';c=read(p);c.update(updated_utc=utc(),active_process=False,next_action='Inspect R46 technical error; preserve completed work; no blind restart.')
    for exp in c['experiments']:
        if exp['id']=='R46':exp['stage']='ERROR_NEEDS_INSPECTION'
    save(p,c);raise
finally:
    lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_UNLCK,1);lock.close()
