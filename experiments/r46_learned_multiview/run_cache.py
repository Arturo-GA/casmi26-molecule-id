import sys,subprocess,msvcrt,traceback
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
lock=(HERE/'cache.lock').open('a+b');lock.seek(0)
if not lock.read(1):lock.write(b'0');lock.flush()
lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
try:
    assert not (HERE/'FIT_CACHE_COMPLETE.json').exists()
    for script,exe in [('prepare.py',CPU),('extract.py',GPU),('validation_features.py',CPU)]:
        subprocess.run([str(exe),'-I','-B',str(HERE/script)],cwd=ROOT,check=True,creationflags=subprocess.CREATE_NO_WINDOW)
    p=ROOT/'experiments/research_cycle_20261104.json';c=read(p)
    c.update(updated_utc=utc(),current_experiment='R46',active_process=False,active_state=HERE.relative_to(ROOT).as_posix()+'/state.json',next_action='Implement and smoke-test 3 selectors x3seeds from R46/TRAINING_PLAN.txt; freeze before fitting; do not mark R46 complete at cache completion.')
    for e in c['experiments']:
        if e['id']=='R46':e['stage']='CACHE_READY_FOR_TRAINING'
    save(p,c)
    with (ROOT/'experiments/STATUS.txt').open('a',encoding='utf8') as f:f.write('\n\n'+utc()+' R46 CACHE_READY_FOR_TRAINING: frozenR34fit32768 multi-view logits/features; A/Bencodings reused fromR44/R45. No new selector weights trained yet. Continue TRAINING_PLAN.txt without asking permission; full cycle remains ACTIVE.\n')
except BaseException as e:
    state('CACHE_ERROR_NO_AUTOMATIC_RETRY',active_process=False,pid=None,error=repr(e),traceback=traceback.format_exc());raise
finally:
    lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_UNLCK,1);lock.close()
