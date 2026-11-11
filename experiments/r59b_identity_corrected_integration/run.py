"""Single coordinator for audited corrected continuation, no remote actions."""
import sys,subprocess,traceback
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *

def main():
    assert not (HERE/'PROCESS_RECEIPT.json').exists() and not (HERE/'RESULTS.json').exists()
    assert read(HERE/'PREFLIGHT.json')['status']=='PASS';disk()
    with (HERE/'run.lock').open('x',encoding='utf-8') as f:f.write(str(os.getpid()))
    save(HERE/'PROCESS_RECEIPT.json',dict(utc=utc(),pid=os.getpid(),cpu_interpreter=str(CPU),gpu_interpreter=str(GPU),cpu_threads=1,gpu_cap_gib=6))
    for script,exe in [('prepare.py',CPU),('infer.py',GPU),('rank.py',CPU),('evaluate.py',CPU),('audit.py',CPU)]:
        state('RUNNING_'+script.split('.')[0].upper(),active_process=True)
        with (HERE/('phase_'+script.split('.')[0]+'.log')).open('w',encoding='utf-8') as out:
            subprocess.run([str(exe),'-I','-B',str(HERE/script)],cwd=ROOT,check=True,stdout=out,stderr=subprocess.STDOUT)
    report=read(HERE/'RESULTS.json');assert read(HERE/'COMPLETED_REVIEW.json')['status']=='PASS'
    state('COMPLETE_AUDITED',active_process=False,scientific_status=report['status'])
    p=ROOT/'experiments/research_cycle_20261104.json';cycle=read(p)
    cycle.update(active_process=False,updated_utc=utc(),next_action='R61_FULL_BASE_BRIDGE_AND_EXPOSURE_CONTRACT;NO_WEIGHT_TUNING_ON_R10')
    for e in cycle['experiments']:
        if e['id']=='R59B':e.update(stage='COMPLETE_AUDITED',scientific_status=report['status'])
    save(p,cycle)
    with (ROOT/'experiments/STATUS.txt').open('a',encoding='utf-8') as f:f.write('\n'+utc()+' R59B '+report['status']+'; identity correction, unchanged fixed public-scorer integration audited. No full0.480claim/submission/reserves. Next R61 bridge.\n')

if __name__=='__main__':
    try:main()
    except Exception:
        error=traceback.format_exc();state('FAILED',active_process=False,error=error);save(HERE/'FAILURE.json',dict(utc=utc(),error=error))
        p=ROOT/'experiments/research_cycle_20261104.json';cycle=read(p);cycle.update(active_process=False,updated_utc=utc(),next_action='RECONCILE_R59B_FAILURE_BEFORE_ANY_RETRY');save(p,cycle)
        raise
