"""Single locked R35 process. Never launches a submission or another experiment."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from r35_common import *
import msvcrt,traceback

def main():
    lock=(HERE/'run.lock').open('a+b');lock.seek(0)
    if lock.read(1)==b'':lock.write(b'0');lock.flush()
    lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    try:
        assert read(HERE/'state.json')['stage']=='READY_TO_START','Reconcile existing state; no automatic resume'
        frozen=read(HERE/'RUN_FREEZE.json')
        for name,digest in frozen['files'].items():assert sha(ROOT/name)==digest,('Changed frozen source',name)
        disk();state('STARTED',active_process=True,pid=os.getpid(),started_utc=utc(),freeze_sha256=sha(HERE/'RUN_FREEZE.json'))
        log('R35_STARTED',pid=os.getpid(),cpu_threads=1,new_gpu_training=False)
        def verify_implementation():
            for name,digest in frozen['files'].items():
                if name.endswith(('.py','.txt','.ps1')):assert sha(ROOT/name)==digest,('Implementation changed while running',name)
        from catalogue import build
        build()
        verify_implementation()
        from retrieval import score
        score()
        verify_implementation()
        from audit_ranking import main as audit
        audit()
        verify_implementation()
        from analyze import main as analyze
        analyze()
    except BaseException as exc:
        state('STOPPED_ERROR_REQUIRES_REVIEW',active_process=False,error=repr(exc),traceback=traceback.format_exc())
        traceback.print_exc();raise
    finally:
        lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_UNLCK,1);lock.close()

if __name__=='__main__':main()
