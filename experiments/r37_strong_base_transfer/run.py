import sys,subprocess,traceback,msvcrt
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *

def call(script,python=CPU_PYTHON):
    subprocess.run([str(python),'-I','-B',str(HERE/script)],check=True,cwd=str(ROOT),creationflags=subprocess.CREATE_NO_WINDOW)

def main():
    lock=(HERE/'run.lock').open('a+b');lock.seek(0)
    if lock.read(1)==b'':lock.write(b'0');lock.flush()
    lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    try:
        assert read(HERE/'state.json')['stage']=='READY_TO_RUN'
        freeze=read(HERE/'RUN_FREEZE.json')
        for name,digest in freeze['files'].items():assert sha(ROOT/name)==digest,name
        disk();state('GPU_INFERENCE',active_process=True,pid=os.getpid(),started_utc=utc(),freeze_sha256=sha(HERE/'RUN_FREEZE.json'))
        call('infer.py',TORCH_PYTHON)
        state('CPU_CANDIDATE_SCORING',active_process=True,pid=os.getpid())
        from core import prepare_scores
        prepare_scores()
        state('CALIBRATION_AND_EVALUATION',active_process=True,pid=os.getpid())
        call('evaluate.py')
        for name,digest in freeze['files'].items():assert sha(ROOT/name)==digest,name
        log('R37_FINISHED_PENDING_AUDIT',status=read(HERE/'state.json')['stage'])
    except Exception as exc:
        state('ERROR_NO_AUTOMATIC_RETRY',active_process=False,error=repr(exc),traceback=traceback.format_exc())
        raise
    finally:
        lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_UNLCK,1);lock.close()

if __name__=='__main__':main()
