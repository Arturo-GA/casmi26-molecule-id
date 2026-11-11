"""Unique continuation after diagnosed Windows state I/O failure; no fresh runner."""
import sys,subprocess,traceback,msvcrt
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from r49_common import *
lock=(HERE/'run.lock').open('a+b');lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
try:
    assert (HERE/'OPERATIONAL_REPAIR.json').exists() and not (HERE/'PREPARED.json').exists()
    for script,exe in [('continue_preparation.py',CPU),('infer.py',GPU),('evaluate.py',CPU),('audit.py',CPU)]:
        disk()
        with (HERE/('phase_'+script[:-3]+'.log')).open('wb') as output:subprocess.run([str(exe),'-I','-B',str(HERE/script)],cwd=ROOT,check=True,creationflags=subprocess.CREATE_NO_WINDOW,stdout=output,stderr=subprocess.STDOUT,env=dict(os.environ,PYTHONIOENCODING='utf-8',PYTHONUNBUFFERED='1'))
    result=read(HERE/'RESULTS.json');assert read(HERE/'COMPLETED_REVIEW.json')['status']=='AUDIT_PASSED';path=ROOT/'experiments/research_cycle_20261104.json';c=read(path);assert c['current_experiment']=='R49';c.update(updated_utc=utc(),active_process=False,next_action=result['next_action'])
    for exp in c['experiments']:
        if exp['id']=='R49':exp.update(stage='COMPLETE_AUDITED_COMPONENT',scientific_status=result['status'])
    save(path,c)
    with (ROOT/'experiments/STATUS.txt').open('a',encoding='utf8') as f:f.write('\n\n'+utc()+' R49 '+result['status']+'; retained public scorer/timsTOF observed development; componentonly,NOTfull0.480. Saved preparation resumed after Windows state-write denial; no newtraining/submission/reserve. Next:'+result['next_action']+'\n')
except BaseException as ex:
    state('CONTINUATION_ERROR_NEEDS_INSPECTION',active_process=False,pid=None,error=repr(ex),traceback=traceback.format_exc());path=ROOT/'experiments/research_cycle_20261104.json';c=read(path);c.update(updated_utc=utc(),active_process=False,next_action='Inspect R49 explicit phase log and completed artifacts; no automatic retry.')
    for exp in c['experiments']:
        if exp['id']=='R49':exp['stage']='ERROR_NEEDS_INSPECTION'
    save(path,c);raise
finally:
    lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_UNLCK,1);lock.close()
