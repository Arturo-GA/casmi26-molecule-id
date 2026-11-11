"""Private, isolated complete0480 arm; no answer table or submission API."""
import os
for n in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[n]='1'
os.environ.update(PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1',PYTHONHASHSEED='0',MPLBACKEND='Agg')
import hashlib,json,shutil,signal,subprocess,sys,time,traceback
from pathlib import Path
ROOT=Path('/kaggle/working');PIN='f7b4863f904a33cf223b20dcb32df0bac778f25b29d5aafa565b0c636ff16030';ARM='baseline_observer'
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()
def main():
    started=time.monotonic()
    hits=[p for p in Path('/kaggle/input').rglob('launch_manifest.json') if sha(p)==PIN]
    assert len(hits)==1,'Expected one pinned payload'
    marker=hits[0];manifest=json.loads(marker.read_text());assert manifest['experiment']=='R68_FULL_MASS_REPAIR'
    assert ARM in manifest['arms']
    payload=ROOT/'r68_payload';payload.mkdir(exist_ok=False)
    for name,digest in manifest['files'].items():
        assert Path(name).name==name and sha(marker.parent/name)==digest,name
        shutil.copyfile(marker.parent/name,payload/name)
    shutil.copyfile(marker,payload/'launch_manifest.json')
    os.environ['PYTHONPATH']=str(payload)+os.pathsep+os.environ.get('PYTHONPATH','')
    os.environ.update(R68_ARM=ARM,R68_PAYLOAD=str(payload),R68_MASK_AUDIT_DIR=str(ROOT))
    log=ROOT/'r68_full_base.log'
    with log.open('w') as out:
        process=subprocess.Popen([sys.executable,'-u',str(payload/'public_adapter.py'),str(payload)],
          cwd=ROOT,stdout=out,stderr=subprocess.STDOUT,env=os.environ.copy(),start_new_session=True)
        previous=''
        try:
            while True:
                try:code=process.wait(timeout=30);break
                except subprocess.TimeoutExpired:
                    elapsed=time.monotonic()-started
                    if elapsed>=7200:raise TimeoutError('R68 hard limit120min; no retry')
                    with log.open('rb') as f:
                        f.seek(0,2);size=f.tell();f.seek(max(0,size-2400));tail=f.read().decode('utf-8',errors='replace')
                    lines=[s[:300] for s in tail.splitlines() if s.strip()];new=' | '.join(lines[-3:])
                    if new!=previous:print('R68_PROGRESS',ARM,round(elapsed/60,1),new,flush=True);previous=new
        except BaseException:
            if process.poll() is None:
                os.killpg(process.pid,signal.SIGTERM)
                try:process.wait(timeout=10)
                except subprocess.TimeoutExpired:os.killpg(process.pid,signal.SIGKILL);process.wait()
            raise
    if code!=0:
        print(log.read_text(errors='replace')[-7000:],flush=True)
        raise RuntimeError('Full pipeline exit '+str(code))
    result=json.loads((ROOT/'r68_complete.json').read_text())
    assert result['status']=='COMPLETE_FULL0480_MASKED_ARM' and result['arm']==ARM
    for name,digest in result['files'].items():assert sha(ROOT/name)==digest,name
    result['elapsed_seconds']=time.monotonic()-started
    (ROOT/'r68_complete.json').write_text(json.dumps(result,indent=2))
    print('R68_COMPLETE',json.dumps(result),flush=True)
if __name__=='__main__':
    try:main()
    except Exception:
        err=traceback.format_exc();(ROOT/'r68_failure.json').write_text(json.dumps(dict(arm=ARM,error=err),indent=2));print(err,flush=True);raise
