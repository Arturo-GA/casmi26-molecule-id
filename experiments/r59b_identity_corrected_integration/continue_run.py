"""Continue AFTER valid PREPARED receipt; original end-of-print failure retained."""
import sys,subprocess,traceback,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *

def main():
    assert not (HERE/'CONTINUATION_RECEIPT.json').exists()
    assert not (HERE/'SCORE_FREEZE.json').exists() and not (HERE/'RESULTS.json').exists()
    repair=read(HERE/'OPERATIONAL_CONTINUATION.json')
    assert sha(HERE/'PREPARED.json')==repair['prepared_sha256']
    assert read(HERE/'PREPARED.json')['status']=='QUERY_ONLY_INPUTS_FROZEN'
    for name,h in read(HERE/'PREPARED.json')['files'].items():assert sha(HERE/'inputs'/name)==h,name
    assert "NameError: name 'json' is not defined" in (HERE/'phase_prepare.log').read_text(encoding='utf-8')
    assert sha(HERE/'prepare.py')==repair['unchanged_prepare_sha256']
    save(HERE/'CONTINUATION_RECEIPT.json',dict(utc=utc(),pid=os.getpid(),prepared_reused=True,prepare_rerun=False))
    for script,exe in [('infer.py',GPU),('rank.py',CPU),('evaluate.py',CPU),('audit.py',CPU)]:
        state('RUNNING_'+script.split('.')[0].upper(),active_process=True)
        with (HERE/('phase_'+script.split('.')[0]+'.log')).open('w',encoding='utf-8') as out:
            subprocess.run([str(exe),'-I','-B',str(HERE/script)],cwd=ROOT,check=True,stdout=out,stderr=subprocess.STDOUT)
    result=read(HERE/'RESULTS.json');review=read(HERE/'COMPLETED_REVIEW.json');assert review['status']=='PASS'
    state('COMPLETE_AUDITED',active_process=False,scientific_status=result['status'])
    cpath=ROOT/'experiments/research_cycle_20261104.json';cycle=read(cpath)
    cycle.update(active_process=False,updated_utc=utc(),next_action='R61_FULL_BASE_BRIDGE_AND_EXPOSURE_CONTRACT;NO_WEIGHT_TUNING_ON_R10')
    for e in cycle['experiments']:
        if e['id']=='R59B':e.update(stage='COMPLETE_AUDITED',scientific_status=result['status'])
    save(cpath,cycle)
    with (ROOT/'experiments/STATUS.txt').open('a',encoding='utf-8') as f:f.write('\n'+utc()+' R59B '+result['status']+'; public-component continuation audited; valid prepared inputs reused after terminal logging failure. No full0.480claim/submission/reserve.\n')
    print(json.dumps(dict(status=result['status'],metrics=result['metrics'],new=result['new_outside_context'])),flush=True)

if __name__=='__main__':
    try:main()
    except Exception:
        error=traceback.format_exc();state('FAILED',active_process=False,error=error);save(HERE/'CONTINUATION_FAILURE.json',dict(utc=utc(),error=error));raise
