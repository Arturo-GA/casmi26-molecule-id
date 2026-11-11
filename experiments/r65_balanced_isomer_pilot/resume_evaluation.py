"""One inference-only repair, guarded by receipts. Never train or resume runner."""
import sys,os,msvcrt,subprocess,gc,traceback
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from runtimee import *
from infer_math import infer_math

def main():
    lock=(E/'run.lock').open('a+b');lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    assert not(E/'REPAIR_STARTED.json').exists()
    assert c.read(E/'WEIGHT_AUDIT.json')['status']=='PASS_ALLOWED_PARAMETER_CHANGES'
    for manifest in ('RUN_FREEZE.json','REPAIR_FREEZE.json'):
        for n,h in c.read(E/manifest)['files'].items():assert c.sha(c.ROOT/n)==h,n
    trained=c.read(E/'TRAINING_COMPLETE.json')
    for n,h in trained['files'].items():assert c.sha(E/n)==h,n
    cfg,data,contract,encoder,heads,tail=load()
    for name,h in heads.items():h.load_state_dict(torch.load(E/f'models/{name}.pt',map_location='cpu',weights_only=False)['model'])
    tail.load_state_dict(torch.load(E/'models/updated_tail.pt',map_location='cpu',weights_only=False)['model'])
    c.save(E/'REPAIR_STARTED.json',dict(utc=c.utc(),pid=os.getpid(),repair_freeze_sha256=c.sha(E/'REPAIR_FREEZE.json'),training=False))
    cycle('INFERENCE_ONLY_BACKEND_REPAIR',True,pid=os.getpid(),repair_launch_utc=c.utc(),training_repeated=False)
    state('INFERENCE_ONLY_BACKEND_REPAIR',active_process=True,pid=os.getpid())
    infer_math(data,contract,encoder,heads,tail)
    del data,contract,encoder,heads,tail,h;gc.collect();torch.cuda.empty_cache()
    state('CPU_EVALUATION',active_process=True,pid=os.getpid())
    subprocess.run([str(c.CPU),'-X','utf8','-I','-B',str(E/'evaluate_math.py')],cwd=c.ROOT,check=True,timeout=1200)
    state('COMPLETE_PENDING_REVIEW',active_process=False,pid=os.getpid())

if __name__=='__main__':
    try:main()
    except Exception as exc:
        state('REPAIR_FAILED_INSPECT',active_process=False,error=repr(exc),traceback=traceback.format_exc())
        cycle('REPAIR_FAILED_INSPECT',False,error=repr(exc));raise
