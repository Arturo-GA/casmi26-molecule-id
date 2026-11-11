"""Private R67B component pilot. No training, answer table or submission API."""
import os
for n in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[n]='1'
os.environ.update(PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1',PYTHONHASHSEED='0',MPLBACKEND='Agg')
import hashlib,json,shutil,signal,subprocess,sys,time,traceback
from pathlib import Path
ROOT=Path('/kaggle/working');PIN='51bbdc62947e965c2f3d62d6180b14b961da15f055d874df6e16e09555e62000'
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()
def main():
    started=time.monotonic()
    hits=[p for p in Path('/kaggle/input').rglob('launch_manifest.json') if sha(p)==PIN]
    assert len(hits)==1,'Expected one pinned payload'
    marker=hits[0];manifest=json.loads(marker.read_text());assert manifest['experiment']=='R67B_GENERATION_REPAIRS'
    payload=ROOT/'r67b_payload';payload.mkdir(exist_ok=False)
    for name,digest in manifest['files'].items():
        assert Path(name).name==name and sha(marker.parent/name)==digest,name
        shutil.copyfile(marker.parent/name,payload/name)
    shutil.copyfile(marker,payload/'launch_manifest.json')
    os.environ['PYTHONPATH']=str(payload)+os.pathsep+os.environ.get('PYTHONPATH','')
    log=ROOT/'r67b_component.log'
    with log.open('w') as out:
        process=subprocess.Popen([sys.executable,'-u',str(payload/'component_runner.py'),str(payload)],
          cwd=ROOT,stdout=out,stderr=subprocess.STDOUT,env=os.environ.copy(),start_new_session=True)
        previous=''
        try:
            while True:
                try:code=process.wait(timeout=30);break
                except subprocess.TimeoutExpired:
                    elapsed=time.monotonic()-started
                    if elapsed>=5400:raise TimeoutError('R67B hard limit90min; no retry')
                    with log.open('rb') as f:
                        f.seek(0,2);size=f.tell();f.seek(max(0,size-2400));tail=f.read().decode('utf-8',errors='replace')
                    lines=[s[:300] for s in tail.splitlines() if s.strip()];new=' | '.join(lines[-3:])
                    if new!=previous:print('R67B_PROGRESS',round(elapsed/60,1),new,flush=True);previous=new
        except BaseException:
            if process.poll() is None:
                os.killpg(process.pid,signal.SIGTERM)
                try:process.wait(timeout=10)
                except subprocess.TimeoutExpired:os.killpg(process.pid,signal.SIGKILL);process.wait()
            raise
    if code!=0:
        print(log.read_text(errors='replace')[-7000:],flush=True)
        raise RuntimeError('Component exit '+str(code))
    result=json.loads((ROOT/'r67b_complete.json').read_text())
    assert result['status']=='COMPLETE_ENGINE1_TECHNICAL_ONLY'
    print('R67B_COMPLETE',json.dumps(result),flush=True)
if __name__=='__main__':
    try:main()
    except Exception:
        err=traceback.format_exc();(ROOT/'r67b_failure.json').write_text(json.dumps(dict(error=err),indent=2));print(err,flush=True);raise
