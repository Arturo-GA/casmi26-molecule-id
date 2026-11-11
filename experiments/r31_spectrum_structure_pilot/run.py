"""Single bounded coordinator for this new pilot only; never submits to Kaggle."""
import sys,subprocess,traceback
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from utils import *
CPU=ROOT/'.venv/Scripts/python.exe'
TORCH=Path(r'C:\Users\Arturo\Documents\Codex\2026-10-04\https-github-com-arturo-ga-https\work\rsna-active\.venv\Scripts\python.exe')

def main():
    assert read(HERE/'checks/preflight.json')['status']=='PASS_GPU_PREFLIGHT'
    assert read(HERE/'checks/input_audit.json')['status']=='PASS_INPUT_AUDIT'
    assert read(HERE/'reference_manifest.json')['status']=='PREPARED_FIXED_REFERENCE'
    with (HERE/'RUN.lock').open('x',encoding='utf-8') as f:json.dump(dict(pid=os.getpid(),utc=utc()),f)
    files=['run.py','train.py','model.py','utils.py','infer.py','evaluate.py','PROTOCOL.txt','DESIGN.txt']
    freeze=dict(utc=utc(),code={n:sha(HERE/n) for n in files},data=sha(HERE/'prepared_manifest.json'),reference=sha(HERE/'reference_manifest.json'),
        budget_seconds=18000,estimated_training_minutes='15-30',estimated_evaluation_audit_minutes='20-40',submission=False)
    save(HERE/'run_freeze.json',freeze);begin=time.monotonic();times={}
    state=dict(status='RUNNING',pid=os.getpid(),started_utc=utc(),stage='train',times=times,active_process=True,confirmation_reserved_read=False)
    save(HERE/'run_state.json',state)
    try:
        for stage,exe,limit in [('train',TORCH,14500),('infer',TORCH,1200),('evaluate',CPU,600)]:
            for n,digest in freeze['code'].items():assert sha(HERE/n)==digest,n
            state.update(stage=stage,updated_utc=utc());save(HERE/'run_state.json',state);start=time.monotonic()
            print('R31 START',stage,flush=True)
            with (HERE/(stage+'.log')).open('w',encoding='utf-8') as log:
                p=subprocess.run([str(exe),'-I','-B','-u',str(HERE/(stage+'.py'))],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,
                    timeout=min(limit,18000-(time.monotonic()-begin)),creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
            times[stage]=time.monotonic()-start
            if p.returncode:
                print((HERE/(stage+'.log')).read_text(encoding='utf-8',errors='replace')[-2500:],flush=True)
                raise RuntimeError(stage+' failed '+str(p.returncode))
            print('R31 COMPLETE',stage,round(times[stage],2),flush=True)
        state.update(status='COMPLETE_PENDING_AUDIT',result=read(HERE/'results/evaluation.json')['status'],seconds=time.monotonic()-begin,updated_utc=utc(),active_process=False)
    except Exception as e:
        state.update(status='ERROR_NO_AUTOMATIC_RETRY',error=repr(e),traceback=traceback.format_exc(),seconds=time.monotonic()-begin,active_process=False,updated_utc=utc())
        save(HERE/'run_state.json',state);raise
    save(HERE/'run_state.json',state);print(json.dumps(state,indent=2),flush=True)

if __name__=='__main__':main()
