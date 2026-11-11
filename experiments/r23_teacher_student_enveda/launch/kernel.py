"""R23 private blind Enveda baseline + label-free evidence. No scoring or training."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[k]='1'
os.environ.update(MPLBACKEND='Agg',PYTHONHASHSEED='0',PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1',NUMBA_CACHE_DIR='/kaggle/working/numba')
import hashlib,json,shutil,signal,subprocess,sys,time,traceback
from pathlib import Path
ROOT=Path('/kaggle/working');START=time.monotonic();DEADLINE=START+28000;times={}
PINNED_MANIFEST_SHA='f4264cc7fca88fd3e751dbdda28b55d137e6a9d926a2b70f19275458e2e2f7f2'
def read(p):return json.loads(p.read_text())
def save(p,x):p.write_text(json.dumps(x,indent=2))
def stage(name,args,maximum):
    remaining=DEADLINE-time.monotonic();assert remaining>120;limit=min(maximum,remaining-60);begin=time.monotonic()
    print('STAGE START',name,'limit_seconds',int(limit),flush=True);save(ROOT/'pipeline_state.json',dict(stage=name,status='RUNNING',times=times))
    logpath=ROOT/(name+'.log');last=''
    with logpath.open('w') as log:
        p=subprocess.Popen([sys.executable,'-u',*map(str,args)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,env=os.environ.copy())
        while p.poll() is None:
            try:p.wait(timeout=min(30,max(.1,limit-(time.monotonic()-begin))))
            except subprocess.TimeoutExpired:
                if time.monotonic()-begin>=limit:
                    os.killpg(p.pid,signal.SIGTERM)
                    try:p.wait(timeout=15)
                    except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait()
                    raise TimeoutError(name+' exceeded budget; no retry')
                with logpath.open('rb') as f:f.seek(0,2);size=f.tell();f.seek(max(0,size-2000));tail=f.read().decode(errors='replace')
                message=' | '.join(tail.splitlines()[-3:])[-700:]
                if message!=last:print('PROGRESS',name,round((time.monotonic()-begin)/60,1),message,flush=True);last=message
    if p.returncode:
        print(logpath.read_text(errors='replace')[-8000:],flush=True);raise RuntimeError(name+' failed '+str(p.returncode))
    times[name]=time.monotonic()-begin;print('STAGE COMPLETE',name,round(times[name],2),flush=True)
def main():
    ROOT.mkdir(exist_ok=True);os.chdir(ROOT)
    marker=next(p for p in Path('/kaggle/input').rglob('launch_manifest.json') if read(p).get('experiment')=='R23-TEACHER-ENVEDA')
    assert hashlib.sha256(marker.read_bytes()).hexdigest()==PINNED_MANIFEST_SHA
    manifest=read(marker);payload=ROOT/'payload';payload.mkdir();checked=0
    for name,digest in manifest['files'].items():
        assert Path(name).name==name
        src=marker.parent/name;assert hashlib.sha256(src.read_bytes()).hexdigest()==digest,name
        shutil.copyfile(src,payload/name);checked+=1
    shutil.copyfile(marker,payload/'launch_manifest.json');engine=payload/'engine';engine.mkdir()
    for name in ('common.py','graph_fragments.py','gpu_features.py','prepare.py'):shutil.copyfile(payload/('engine_'+name),engine/name)
    os.environ.update(R23_PAYLOAD=str(payload),R23_AUDIT_DIR=str(ROOT),PYTHONPATH=str(payload)+os.pathsep+os.environ.get('PYTHONPATH',''))
    save(ROOT/'payload_mount_audit.json',dict(status='PASS',files_checked=checked,manifest_sha256=PINNED_MANIFEST_SHA,answer_file_present=False))
    print('R23 PAYLOAD VERIFIED',checked,'files; answers not uploaded',flush=True)
    stage('00_preflight',[payload/'preflight.py',payload,ROOT/'preflight'],600)
    stage('01_masked_public_baseline',[payload/'public_adapter.py',payload],26000)
    assert read(ROOT/'r10_baseline_integrity.json')['status']=='PASS','Full strong baseline did not pass; no blind comparison allowed'
    shutil.copyfile(ROOT/'r10_baseline_0479.csv',ROOT/'r23_baseline.csv')
    if (ROOT/'submission.csv').exists():(ROOT/'submission.csv').rename(ROOT/'benchmark_not_for_submission.csv')
    stage('02_teacher_evidence',[payload/'make_features.py','--queries',payload/'queries.parquet','--baseline',ROOT/'r23_baseline.csv','--library',ROOT/'neural_candidate_features.parquet','--engine',engine,'--work',ROOT/'teacher_features'],1200)
    save(ROOT/'pipeline_complete.json',dict(status='BASELINE_AND_EVIDENCE_READY',times=times,seconds=time.monotonic()-START,teacher_decisions_pending=100,labels_opened=False,student_training=False,competition_submission=False))
    save(ROOT/'pipeline_state.json',read(ROOT/'pipeline_complete.json'));print('R23 READY FOR INDIVIDUAL BLIND TEACHER REVIEW',flush=True)
if __name__=='__main__':
    try:main()
    except Exception as e:
        ROOT.mkdir(exist_ok=True);save(ROOT/'pipeline_failure.json',dict(error=repr(e),traceback=traceback.format_exc(),times=times,elapsed_seconds=time.monotonic()-START));raise
