import sys,subprocess,msvcrt,traceback
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from r39_common import *
lock=(HERE/'run.lock').open('a+b');lock.seek(0)
if not lock.read(1):lock.write(b'0');lock.flush()
lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
try:
    assert read(HERE/'state.json')['stage']=='READY_TO_RUN'
    freeze=read(HERE/'RUN_FREEZE.json')
    for p,h in freeze['files'].items():assert sha(ROOT/p)==h,p
    disk();state('STARTING_TRAINING',active_process=True,pid=os.getpid(),started_utc=utc(),freeze_sha256=sha(HERE/'RUN_FREEZE.json'))
    for script,interpreter in [('train.py',TORCH_PYTHON),('infer.py',TORCH_PYTHON),('evaluate.py',CPU_PYTHON)]:
        subprocess.run([str(interpreter),'-I','-B',str(HERE/script)],cwd=ROOT,check=True,creationflags=subprocess.CREATE_NO_WINDOW)
    for p,h in freeze['files'].items():assert sha(ROOT/p)==h,p
except Exception as e:
    state('ERROR_NO_AUTOMATIC_RETRY',active_process=False,pid=None,error=repr(e),traceback=traceback.format_exc());raise
finally:
    lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_UNLCK,1);lock.close()
