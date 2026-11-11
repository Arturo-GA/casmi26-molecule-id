import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
import msvcrt,traceback

def main():
    lock=(HERE/'run.lock').open('a+b');lock.seek(0)
    if lock.read(1)==b'':lock.write(b'0');lock.flush()
    lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    try:
        assert read(HERE/'state.json')['stage']=='READY_TO_START','Reconcile state before any repeat'
        frozen=read(HERE/'RUN_FREEZE.json')
        for name,digest in frozen['files'].items():assert sha(ROOT/name)==digest,('Changed frozen input',name)
        state('STARTED',active_process=True,pid=os.getpid(),started_utc=utc(),freeze_sha256=sha(HERE/'RUN_FREEZE.json'))
        log('R36_STARTED',pid=os.getpid(),cpu_threads=1,gpu_required=False)
        from experiment import execute
        execute()
        for name,digest in frozen['files'].items():
            if name.endswith(('.py','.txt','.ps1')):assert sha(ROOT/name)==digest,('Code changed during run',name)
    except BaseException as exc:
        state('STOPPED_ERROR_REQUIRES_REVIEW',active_process=False,error=repr(exc),traceback=traceback.format_exc())
        traceback.print_exc();raise
    finally:
        lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_UNLCK,1);lock.close()

if __name__=='__main__':main()
