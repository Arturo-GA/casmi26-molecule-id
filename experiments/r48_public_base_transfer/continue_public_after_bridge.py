"""Documented continuation after CPU/GPU file-format bridge, no repeated prep."""
import sys,subprocess,traceback,msvcrt
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from r48_common import *
CPU=ROOT/'.venv/Scripts/python.exe'
lock=(HERE/'public_run.lock').open('a+b');lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
try:
    assert (HERE/'BRIDGE_REPAIR.json').exists() and (HERE/'PUBLIC_PREPARED.json').exists()
    assert not (HERE/'PUBLIC_PREDICTION_FREEZE.json').exists() and not (HERE/'RESULTS.json').exists()
    for script,exe in [('infer_public.py',GPU),('evaluate_public.py',CPU),('audit_public.py',CPU)]:
        # Explicit stage logs retain child tracebacks on Windows CREATE_NO_WINDOW.
        with (HERE/('phase_'+script[:-3]+'.log')).open('wb') as output:
            subprocess.run([str(exe),'-I','-B',str(HERE/script)],cwd=ROOT,check=True,creationflags=subprocess.CREATE_NO_WINDOW,
                stdout=output,stderr=subprocess.STDOUT,env=dict(os.environ,PYTHONIOENCODING='utf-8',PYTHONUNBUFFERED='1'))
    result=read(HERE/'RESULTS.json');assert read(HERE/'COMPLETED_REVIEW.json')['status']=='AUDIT_PASSED'
    path=ROOT/'experiments/research_cycle_20261104.json';c=read(path);c.update(updated_utc=utc(),active_process=False,next_action=result['next_action'])
    for exp in c['experiments']:
        if exp['id']=='R48':exp.update(stage='COMPLETE_AUDITED_COMPONENT',scientific_status=result['status'])
    save(path,c)
    with (ROOT/'experiments/STATUS.txt').open('a',encoding='utf8') as f:f.write('\n\n'+utc()+' R48 '+result['status']+'; public-neural+CUSTOMonly,NOTwhole0.480. CPU/GPUreferencebridge fixed missingpyarrow,no package changes or repeated canonicalization. No newtraining/submission/reserve. Next:'+result['next_action']+'\n')
except BaseException as ex:
    state('PUBLIC_CONTINUATION_ERROR_NO_RETRY',active_process=False,pid=None,error=repr(ex),traceback=traceback.format_exc())
    path=ROOT/'experiments/research_cycle_20261104.json';c=read(path);c.update(updated_utc=utc(),active_process=False,next_action='Inspect explicit R48 phase log and completed outputs; do not relax replay or repeat completed work.')
    for exp in c['experiments']:
        if exp['id']=='R48':exp['stage']='ERROR_NEEDS_INSPECTION'
    save(path,c);raise
finally:
    lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_UNLCK,1);lock.close()
