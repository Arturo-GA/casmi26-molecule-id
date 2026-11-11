"""Single sequential CPU/GPU coordinator; no remote actions."""
import sys,subprocess,traceback
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *

def main():
    assert not (HERE/'LAUNCH_RECEIPT.json').exists() and not (HERE/'RESULTS.json').exists()
    assert read(HERE/'PREFLIGHT.json')['status']=='PASS';disk()
    save(HERE/'LAUNCH_RECEIPT.json',dict(utc=utc(),pid=os.getpid(),cpu_interpreter=str(CPU),gpu_interpreter=str(GPU),cpu_threads=1,gpu_cap_gib=6))
    for file,exe in (('prepare.py',CPU),('infer.py',GPU),('rank.py',CPU),('evaluate.py',CPU),('audit.py',CPU)):
        state('RUNNING_'+file.split('.')[0].upper(),active_process=True)
        with (HERE/('phase_'+file.split('.')[0]+'.log')).open('w',encoding='utf8') as out:
            subprocess.run([str(exe),'-I','-B',str(HERE/file)],cwd=ROOT,check=True,stdout=out,stderr=subprocess.STDOUT)
    result=read(HERE/'RESULTS.json');review=read(HERE/'COMPLETED_REVIEW.json');assert review['status']=='PASS'
    state('COMPLETE_AUDITED',active_process=False,scientific_status=result['status'])
    path=ROOT/'experiments/research_cycle_20261104.json';cycle=read(path)
    cycle.update(active_process=False,updated_utc=utc(),next_action='REVIEW_R59_COMPONENT_BEFORE_DOMAIN_MATCHED_CONFIRMATION_OR_NEW_STRUCTURAL_OBJECTIVE')
    for item in cycle['experiments']:
        if item['id']=='R59':item.update(stage='COMPLETE_AUDITED',scientific_status=result['status'])
    save(path,cycle)
    with (ROOT/'experiments/STATUS.txt').open('a',encoding='utf8') as f:f.write('\n\n'+utc()+' R59 '+result['status']+'; fixed matched-size public-scorer integration audited. No full0.480claim/submission/reserves. Next:'+cycle['next_action']+'\n')

if __name__=='__main__':
    try:main()
    except Exception:
        error=traceback.format_exc();state('FAILED',active_process=False,error=error)
        save(HERE/'FAILURE.json',dict(utc=utc(),error=error,no_automatic_restart=True))
        path=ROOT/'experiments/research_cycle_20261104.json';cycle=read(path)
        cycle.update(active_process=False,updated_utc=utc(),next_action='RECONCILE_R59_FAILURE_BEFORE_ANY_RETRY');save(path,cycle)
        raise
