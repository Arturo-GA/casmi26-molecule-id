import sys,subprocess,msvcrt,traceback
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from r38_common import *
lock=(HERE/'run.lock').open('a+b');lock.seek(0)
if not lock.read(1):lock.write(b'0');lock.flush()
lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
try:
    assert read(HERE/'state.json')['stage']=='READY_TO_RUN'
    freeze=read(HERE/'RUN_FREEZE.json')
    for name,digest in freeze['files'].items():assert sha(ROOT/name)==digest,name
    disk();state('INFERENCE',active_process=True,pid=os.getpid(),started_utc=utc(),freeze_sha256=sha(HERE/'RUN_FREEZE.json'))
    for script,python in [('infer.py',TORCH_PYTHON),('evaluate.py',CPU_PYTHON)]:
        subprocess.run([str(python),'-I','-B',str(HERE/script)],cwd=ROOT,check=True,creationflags=subprocess.CREATE_NO_WINDOW)
    for name,digest in freeze['files'].items():assert sha(ROOT/name)==digest,name
except Exception as exc:
    state('ERROR_NO_AUTOMATIC_RETRY',active_process=False,error=repr(exc),traceback=traceback.format_exc());raise
finally:
    lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_UNLCK,1);lock.close()
