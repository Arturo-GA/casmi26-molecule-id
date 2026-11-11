"""One bounded local diagnostic pipeline. No Kaggle actions, old runners or retries."""
import sys,subprocess,os,traceback
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from utils import *
CPU=ROOT/'.venv/Scripts/python.exe'
TORCH=Path(r'C:\Users\Arturo\Documents\Codex\2026-10-04\https-github-com-arturo-ga-https\work\rsna-active\.venv\Scripts\python.exe')

def main():
    with (HERE/'RUN.lock').open('x',encoding='utf-8') as f:json.dump(dict(pid=os.getpid(),utc=utc()),f)
    begin=time.monotonic();times={};frozen={name:sha(HERE/name) for name in ['PROTOCOL.txt','utils.py','prepare.py','infer.py','evaluate.py','run.py']}
    save(HERE/'run_freeze.json',dict(utc=utc(),code=frozen,estimated_minutes='15-25',cpu_threads=1,local_gpu=True,submission=False))
    state=dict(status='RUNNING',pid=os.getpid(),started_utc=utc(),times=times,confirmation_reserved_read=False)
    try:
        for name,exe,script,limit in [('prepare',CPU,'prepare.py',1800),('infer',TORCH,'infer.py',1200),('evaluate',CPU,'evaluate.py',600)]:
            state.update(stage=name,updated_utc=utc());save(HERE/'state.json',state);print('R30 START',name,flush=True);start=time.monotonic()
            for file,digest in frozen.items():assert sha(HERE/file)==digest,file
            with (HERE/(name+'.log')).open('w',encoding='utf-8') as log:
                result=subprocess.run([str(exe),'-I','-B','-u',str(HERE/script)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,timeout=min(limit,3600-(time.monotonic()-begin)),
                    creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
            times[name]=time.monotonic()-start
            if result.returncode:
                print((HERE/(name+'.log')).read_text(encoding='utf-8',errors='replace')[-4000:],flush=True);raise RuntimeError(name+' exited '+str(result.returncode))
            print('R30 COMPLETE',name,round(times[name],2),flush=True)
        state.update(status='COMPLETE_PENDING_CLOSEOUT',updated_utc=utc(),seconds=time.monotonic()-begin,result=read(HERE/'results/evaluation.json')['status'],active_process=False)
    except Exception as e:
        state.update(status='ERROR_NO_AUTOMATIC_RETRY',updated_utc=utc(),seconds=time.monotonic()-begin,error=repr(e),traceback=traceback.format_exc(),active_process=False)
        save(HERE/'state.json',state);raise
    save(HERE/'state.json',state);print(json.dumps(state,indent=2),flush=True)

if __name__=='__main__':main()
