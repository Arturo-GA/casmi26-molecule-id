import sys,subprocess,traceback,msvcrt
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from r44_common import *
CPU=ROOT/'.venv/Scripts/python.exe'
GPU=Path(r'C:\Users\Arturo\Documents\Codex\2026-10-04\https-github-com-arturo-ga-https\work\rsna-active\.venv\Scripts\python.exe')
assert not (HERE/'launch_receipt.json').exists(),'Reconcile existing launch before any retry'
save(HERE/'launch_receipt.json',dict(utc=utc(),pid=os.getpid(),single_coordinator=True,automatic_retry=False))
lock=(HERE/'run.lock').open('a+b');lock.seek(0)
if not lock.read(1):lock.write(b'0');lock.flush()
lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
try:
    for script,exe in [('prepare.py',CPU),('infer.py',GPU),('evaluate.py',CPU),('audit.py',CPU)]:
        subprocess.run([str(exe),'-I','-B',str(HERE/script)],cwd=ROOT,check=True,creationflags=subprocess.CREATE_NO_WINDOW)
    r=read(HERE/'COMPLETED_REVIEW.json');p=ROOT/'experiments/research_cycle_20261104.json';c=read(p)
    c.update(current_experiment='R45',active_process=False,active_state=HERE.relative_to(ROOT).as_posix()+'/state.json',updated_utc=utc(),next_action=r['next_action'])
    for e in c['experiments']:
        if e['id']=='R45':e.update(stage='COMPLETE_AUDITED',scientific_status=r['scientific_status'])
    save(p,c)
    with (ROOT/'experiments/STATUS.txt').open('a',encoding='utf8') as f:f.write('\n\n'+utc()+' R45 COMPLETE_AUDITED: '+r['scientific_status']+'. Policy copied fromR44, preexistingB2001, no reserve/submission. Next: '+r['next_action']+'\n')
except BaseException as e:
    state('ERROR_NO_AUTOMATIC_RETRY',active_process=False,pid=None,error=repr(e),traceback=traceback.format_exc());raise
finally:
    lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_UNLCK,1);lock.close()
