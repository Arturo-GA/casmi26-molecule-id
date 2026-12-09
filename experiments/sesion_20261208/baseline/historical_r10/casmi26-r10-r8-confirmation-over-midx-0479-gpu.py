"""R10: paired confirmation of frozen R8 on the public MIDX base and new molecules."""
import os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[name]='1'
os.environ['MPLBACKEND']='Agg';os.environ['PYTHONHASHSEED']='0';os.environ['PYTHONUNBUFFERED']='1'
os.environ['NUMBA_CACHE_DIR']='/kaggle/working/r10_numba';os.environ['PYTHONDONTWRITEBYTECODE']='1'
import hashlib,json,shutil,signal,subprocess,sys,time,traceback
from pathlib import Path
ROOT=Path('/kaggle/working');START=time.monotonic();DEADLINE=START+35000

def run(stage,args,maximum):
    remaining=DEADLINE-time.monotonic();assert remaining>120,'Global budget exhausted before '+stage
    timeout=min(maximum,remaining-60);t=time.monotonic()
    print('R10 STAGE START',stage,'maximum_seconds',int(timeout),flush=True)
    with (ROOT/f'r10_{stage}.log').open('w') as log:
        proc=subprocess.Popen([sys.executable,'-u',*map(str,args)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,env=os.environ.copy())
        try:
            last_tail=''
            while True:
                try:
                    code=proc.wait(timeout=min(30,max(.1,timeout-(time.monotonic()-t))));break
                except subprocess.TimeoutExpired:
                    if time.monotonic()-t>=timeout:raise
                    with (ROOT/f'r10_{stage}.log').open('rb') as stream:
                        stream.seek(0,2);size=stream.tell();stream.seek(max(0,size-5000));tail=stream.read().decode('utf-8',errors='replace')
                    lines=[line[:350] for line in tail.splitlines() if line.strip()]
                    recent=' | '.join(lines[-3:])
                    if recent and recent!=last_tail:
                        print('R10 PROGRESS',stage,round((time.monotonic()-t)/60,1),'min',recent,flush=True);last_tail=recent
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid,signal.SIGTERM)
            try:proc.wait(timeout=15)
            except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()
            raise RuntimeError(stage+' exceeded budget; preserved partial artifacts, no retry')
    elapsed=time.monotonic()-t
    if code:
        print((ROOT/f'r10_{stage}.log').read_text(errors='replace')[-14000:],flush=True)
        raise RuntimeError(f'{stage} failed exit={code}')
    print('R10 STAGE COMPLETE',stage,'seconds',round(elapsed,2),flush=True)
    return elapsed

def main():
    ROOT.mkdir(exist_ok=True);os.chdir(ROOT)
    markers=list(Path('/kaggle/input').rglob('launch_manifest.json'))
    marker=next(p for p in markers if json.loads(p.read_text()).get('experiment')=='R10-R8-CONFIRMATION-0479')
    source=marker.parent;pins=json.loads(marker.read_text())
    for name,expected in pins['files'].items():assert hashlib.sha256((source/name).read_bytes()).hexdigest()==expected,name
    payload=ROOT/'r10_payload';payload.mkdir(exist_ok=True)
    for path in source.iterdir():
        if path.is_file():shutil.copyfile(path,payload/path.name)
    os.environ['PYTHONPATH']=str(payload)+os.pathsep+os.environ.get('PYTHONPATH','')
    identity=dict(experiment=pins['experiment'],kernel_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),input_manifest_sha256=hashlib.sha256(marker.read_bytes()).hexdigest(),started_unix=time.time(),hard_budget_seconds=35000,competition_submission=False,private=True)
    (ROOT/'r10_run_identity.json').write_text(json.dumps(identity,indent=2))
    times={};times['preflight']=run('preflight',[payload/'preflight_gpu.py',payload],900)
    # No duplicate smoke baseline: CUDA/code/weight preflight precedes one complete paired inference.
    plan=dict(estimated_hours=[4,8],hard_limit_hours=10,preflight_seconds=times['preflight'],baseline_queries=pins['panel_counts'],weights_frozen=True)
    (ROOT/'r10_resource_plan.json').write_text(json.dumps(plan,indent=2));print('R10 RESOURCE PLAN',json.dumps(plan),flush=True)
    times['public_baseline']=run('public_baseline',[payload/'public_adapter.py',payload],31000)
    times['features']=run('features',[payload/'pack_inference.py',payload,ROOT],1800)
    times['physical_gpu']=run('physical_gpu',[payload/'physical_gpu.py',ROOT/'r10_features'],900)
    times['frozen_r8']=run('frozen_r8',[payload/'score_r8.py',payload,ROOT],1800)
    times['evaluation']=run('evaluation',[payload/'evaluate.py',payload,ROOT],900)
    result=json.loads((ROOT/'r10_metrics.json').read_text());summary=dict(status=result['status'],times=times,elapsed_seconds=time.monotonic()-START,metrics=result['metrics'])
    (ROOT/'r10_complete.json').write_text(json.dumps(summary,indent=2));print('R10 COMPLETE',json.dumps(summary),flush=True)

if __name__=='__main__':
    try:main()
    except Exception as exc:
        ROOT.mkdir(exist_ok=True);(ROOT/'r10_failure.json').write_text(json.dumps(dict(error=repr(exc),traceback=traceback.format_exc(),elapsed_seconds=time.monotonic()-START),indent=2));raise
