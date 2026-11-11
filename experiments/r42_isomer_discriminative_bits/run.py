import sys,subprocess,msvcrt,traceback
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from r42_common import *
lock=(HERE/'run.lock').open('a+b');lock.seek(0)
if not lock.read(1):lock.write(b'0');lock.flush()
lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
try:
    assert read(HERE/'state.json')['stage']=='READY_TO_RUN'
    freeze=read(HERE/'RUN_FREEZE.json')
    for p,h in freeze['files'].items():assert sha(ROOT/p)==h,p
    disk();state('STARTING_TRAINING',active_process=True,pid=os.getpid(),started_utc=utc())
    for script,exe in [('train.py',GPU),('infer.py',GPU),('evaluate.py',CPU),('gpu_replay.py',GPU),('audit_completed.py',CPU)]:
        subprocess.run([str(exe),'-I','-B',str(HERE/script)],cwd=ROOT,check=True,creationflags=subprocess.CREATE_NO_WINDOW)
    for p,h in freeze['files'].items():assert sha(ROOT/p)==h,p
    result=read(HERE/'RESULTS.json');cp=ROOT/'experiments/research_cycle_20261104.json';c=read(cp)
    c.update(updated_utc=utc(),current_experiment='R42',active_process=False,active_state=HERE.relative_to(ROOT).as_posix()+'/state.json',next_action=read(HERE/'COMPLETED_REVIEW.json')['next_action'])
    for e in c['experiments']:
        if e['id']=='R42':e.update(stage='COMPLETE_AUDITED',scientific_status=result['status'])
    save(cp,c)
    with (ROOT/'experiments/STATUS.txt').open('a',encoding='utf8') as f:
        f.write('\n\n'+utc()+' R42 COMPLETE_AUDITED: '+result['status']+'. Three matched arms; no sealed reserves or new Kaggle submission. Autonomous cycle remains ACTIVE; inspect results and proceed to next useful experiment.\n')
except BaseException as e:
    state('ERROR_NO_AUTOMATIC_RETRY',active_process=False,pid=None,error=repr(e),traceback=traceback.format_exc());raise
finally:
    lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_UNLCK,1);lock.close()
