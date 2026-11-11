"""Single bounded private technical smoke. No submission and no coordinator retry."""
import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS']:os.environ[k]='1'
os.environ.update(PYTHONHASHSEED='0',PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1',MPLBACKEND='Agg')
import hashlib,json,shutil,subprocess,sys,time,traceback,signal
from pathlib import Path
ROOT=Path('/kaggle/working');START=time.monotonic();LIMIT=5400;TIMES={};PIN='59ba5bb557ee501cb2f6c83f14a454e68842460272ed9490263caa0f7aad3a0b'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,x):Path(p).write_text(json.dumps(x,indent=2))
def stage(name,args):
    remaining=LIMIT-(time.monotonic()-START);assert remaining>60;begin=time.monotonic();save(ROOT/'r29_state.json',dict(stage=name,status='RUNNING',times=TIMES))
    with (ROOT/(name+'.log')).open('w') as f:
        p=subprocess.Popen([sys.executable,'-u',*map(str,args)],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,start_new_session=True,env=os.environ.copy())
        try:p.wait(timeout=remaining-30)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid,signal.SIGTERM)
            try:p.wait(timeout=15)
            except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait()
            raise RuntimeError('Hard90min budget; no automatic retry')
    TIMES[name]=time.monotonic()-begin
    if p.returncode:
        print((ROOT/(name+'.log')).read_text(errors='replace')[-8000:],flush=True);raise RuntimeError(name+' failed '+str(p.returncode))
    print('R29 STAGE COMPLETE',name,round(TIMES[name],2),flush=True)
def main():
    os.chdir(ROOT);files=[p for p in Path('/kaggle/input').rglob('launch_manifest.json') if sha(p)==PIN];assert len(files)==1
    manifest=json.loads(files[0].read_text());assert manifest['experiment']=='R29-HELD-BASE-SMOKE';payload=ROOT/'payload';payload.mkdir()
    for name,digest in manifest['files'].items():
        assert Path(name).name==name;source=files[0].parent/name;assert sha(source)==digest,name;shutil.copyfile(source,payload/name)
    shutil.copyfile(files[0],payload/'launch_manifest.json');os.environ.update(R29_PAYLOAD=str(payload),R29_AUDIT_DIR=str(ROOT),PYTHONPATH=str(payload),NUMBA_CACHE_DIR=str(ROOT/'numba'))
    save(ROOT/'r29_payload_audit.json',dict(status='PASS',files=len(manifest['files']),sha256=PIN));print('R29 PAYLOAD VERIFIED',len(manifest['files']),flush=True)
    stage('00_preflight',[payload/'preflight.py',payload,ROOT/'preflight'])
    stage('01_held_masked_base',[payload/'public_adapter.py',payload])
    integrity=json.loads((ROOT/'r10_baseline_integrity.json').read_text());assert integrity['status']=='PASS',integrity.get('faults')
    stage('02_student',[payload/'score_student.py',payload,ROOT])
    if (ROOT/'submission.csv').exists():(ROOT/'submission.csv').rename(ROOT/'benchmark_base_not_for_submission.csv')
    result=dict(status='COMPLETE_TECHNICAL_SMOKE',seconds=time.monotonic()-START,times=TIMES,queries=12,confirmation_read=False,competition_submission=False)
    save(ROOT/'r29_complete.json',result);save(ROOT/'r29_state.json',result);print(json.dumps(result,indent=2),flush=True)
if __name__=='__main__':
    try:main()
    except Exception as e:
        save(ROOT/'r29_failure.json',dict(status='ERROR',error=repr(e),traceback=traceback.format_exc(),seconds=time.monotonic()-START,times=TIMES));raise
