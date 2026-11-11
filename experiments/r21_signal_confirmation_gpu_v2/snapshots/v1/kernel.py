"""One private run: blind R21 confirmation, audited decision, then R22 training."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[k]='1'
os.environ.update(MPLBACKEND='Agg',PYTHONHASHSEED='0',PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1',NUMBA_CACHE_DIR='/kaggle/working/numba',CUBLAS_WORKSPACE_CONFIG=':4096:8')
os.environ.pop('CASMI_SYNTHETIC_CHECK',None)
import csv,hashlib,json,shutil,signal,subprocess,sys,time,traceback,zipfile
from pathlib import Path
ROOT=Path('/kaggle/working');START=time.monotonic();DEADLINE=START+35000;times={}
def read(p):return json.loads(p.read_text())
def save(p,x):p.write_text(json.dumps(x,indent=2))
def stage(name,args,maximum):
    remaining=DEADLINE-time.monotonic();assert remaining>120,'Global budget exhausted';limit=min(maximum,remaining-60);begin=time.monotonic();print('STAGE START',name,'limit_seconds',limit,flush=True)
    save(ROOT/'pipeline_state.json',dict(stage=name,status='RUNNING',elapsed=time.monotonic()-START,completed=times))
    with (ROOT/(name+'.log')).open('w') as log:
        p=subprocess.Popen([sys.executable,'-u',*map(str,args)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,env=os.environ.copy());tail0=''
        while p.poll() is None:
            try:p.wait(timeout=min(30,max(.1,limit-(time.monotonic()-begin))))
            except subprocess.TimeoutExpired:
                if time.monotonic()-begin>=limit:
                    os.killpg(p.pid,signal.SIGTERM)
                    try:p.wait(timeout=15)
                    except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait()
                    raise TimeoutError(name+' budget exceeded; no retry')
                with (ROOT/(name+'.log')).open('rb') as f:f.seek(0,2);size=f.tell();f.seek(max(0,size-2500));tail=f.read().decode(errors='replace')
                last=' | '.join(tail.splitlines()[-3:])[-900:]
                if last!=tail0:print('PROGRESS',name,round((time.monotonic()-begin)/60,1),'min',last,flush=True);tail0=last
    if p.returncode:
        print((ROOT/(name+'.log')).read_text(errors='replace')[-12000:],flush=True);raise RuntimeError(name+' failed '+str(p.returncode))
    times[name]=time.monotonic()-begin;print('STAGE COMPLETE',name,times[name],flush=True)
def main():
    global DEADLINE
    ROOT.mkdir(exist_ok=True);os.chdir(ROOT)
    markers=list(Path('/kaggle/input').rglob('launch_manifest.json'));marker=next(p for p in markers if read(p).get('experiment')=='R21-CONFIRM-THEN-R22')
    manifest=read(marker);source=marker.parent;payload=ROOT/'payload';payload.mkdir(exist_ok=True)
    for name,digest in manifest['files'].items():assert hashlib.sha256((source/name).read_bytes()).hexdigest()==digest,name
    for p in source.iterdir():
        if p.is_file():shutil.copyfile(p,payload/p.name)
    with zipfile.ZipFile(payload/'runtime_assets.zip') as z:
        for name in z.namelist():assert not Path(name).is_absolute() and '..' not in Path(name).parts
        z.extractall(payload)
    os.environ['PYTHONPATH']=str(payload)+os.pathsep+os.environ.get('PYTHONPATH','')
    save(ROOT/'pipeline_identity.json',dict(input_manifest_sha256=hashlib.sha256(marker.read_bytes()).hexdigest(),kernel_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),started_unix=time.time(),auto_sequence_authorized=True,competition_submission=False))
    stage('00_public_preflight',[payload/'preflight_gpu.py',payload],900)
    stage('01_signal_and_training_preflight',[payload/'preflight_pipeline.py',payload,ROOT/'checks'],300)
    stage('01b_training_path_preflight',[payload/'preflight_training_path.py',payload,ROOT/'training_path_preflight'],600)
    stage('02_public_baseline',[payload/'public_adapter.py',payload],27000)
    assert read(ROOT/'r10_baseline_integrity.json')['status']=='PASS'
    if (ROOT/'submission.csv').exists():(ROOT/'submission.csv').rename(ROOT/'benchmark_baseline_only.csv')
    stage('03_new_signal_features',[payload/'make_features.py','--queries',payload/'queries.parquet','--baseline',ROOT/'r10_baseline_0479.csv','--library',ROOT/'neural_candidate_features.parquet','--engine',payload/'engine','--work',ROOT/'new_features'],1800)
    stage('04_r21_confirmation',[payload/'confirm.py',payload,ROOT],900)
    decision=read(ROOT/'r21_decision.json');assert decision['status']=='AUDITED_SIGNAL_DECISION' and decision['allow_r22_start']
    DEADLINE=min(DEADLINE,time.monotonic()+5400)
    print('R22 STARTING AFTER AUDITED R21 DECISION; estimated30-90min, remaining_seconds',int(DEADLINE-time.monotonic()),flush=True)
    # Build original candidate pools for frozen research baseline, without query labels.
    bw=ROOT/'pretrain_base';bw.mkdir(exist_ok=True);pools=read(payload/'r22/pretrain_pools.json');(bw/'r10_candidate_context.json').write_text('{}')
    with (bw/'r10_baseline_0479.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['molecule_id','smiles']);w.writerows((mid,';'.join(ss)) for mid,ss in pools.items() if ss)
    inp=bw/'input';inp.mkdir(exist_ok=True);shutil.copyfile(payload/'r22/pretrain_queries.parquet',inp/'queries.parquet')
    stage('05_r22_pack',[payload/'pack_inference.py',inp,bw],1800)
    stage('06_r22_physical',[payload/'physical_gpu.py',bw/'r10_features'],900)
    stage('07_r22_frozen_base',[payload/'r22_code/frozen_base.py',payload,bw],1800)
    stage('08_r22_training_features',[payload/'make_features.py','--queries',payload/'r22/pretrain_queries.parquet','--baseline',bw/'pretrain_baseline.csv','--engine',payload/'engine','--work',ROOT/'pretrain_features'],1800)
    stage('09_r22_training_and_test',[payload/'r22_code/train.py',payload,ROOT],5400)
    save(ROOT/'pipeline_complete.json',dict(status='COMPLETE',elapsed_seconds=time.monotonic()-START,times=times,r21_mode=decision['r22_mode'],r22_status=read(ROOT/'r22_results/evaluation.json')['status'],competition_submission=False))
    save(ROOT/'pipeline_state.json',dict(status='COMPLETE',times=times));print('R21 AND R22 COMPLETE',read(ROOT/'pipeline_complete.json'),flush=True)
if __name__=='__main__':
    try:main()
    except Exception as e:
        ROOT.mkdir(exist_ok=True);save(ROOT/'pipeline_failure.json',dict(error=repr(e),traceback=traceback.format_exc(),times=times,elapsed_seconds=time.monotonic()-START));raise
