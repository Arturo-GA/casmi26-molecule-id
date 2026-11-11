"""Single CPU coordinator; only answer-free diagnostics and deterministic replay."""
import sys,subprocess,traceback
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *

def main():
    assert not (HERE/'RUN_COMPLETE.json').exists()
    with (HERE/'run.lock').open('x',encoding='utf-8') as f:f.write(json.dumps(dict(pid=os.getpid(),utc=utc())))
    save(HERE/'PROCESS_RECEIPT.json',dict(pid=os.getpid(),utc=utc(),cpu_threads=1,gpu=False))
    try:
        for script,receipt in [('audit_inputs.py','R59_INPUT_AUDIT.json'),('replay_rankings.py','CORRECTED_RANKING_FREEZE.json')]:
            assert not (HERE/receipt).exists(),'Reconcile existing receipt before restarting a stage'
            with (HERE/(script+'.log')).open('w',encoding='utf-8') as out:
                subprocess.run([str(ROOT/'.venv/Scripts/python.exe'),'-I','-B',str(HERE/script)],cwd=ROOT,stdout=out,stderr=subprocess.STDOUT,check=True)
        save(HERE/'RUN_COMPLETE.json',dict(utc=utc(),status='AWAITING_POST_FREEZE_IMPACT_REVIEW',gpu=False,labels_read=False))
        state('AWAITING_POST_FREEZE_IMPACT_REVIEW',active_process=False)
    except Exception:
        error=traceback.format_exc();save(HERE/'FAILURE.json',dict(utc=utc(),error=error));state('FAILED',active_process=False,error=error);raise

if __name__=='__main__':main()
