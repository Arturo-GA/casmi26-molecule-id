"""One private CPU-only R70 census. No retries, models or submission API."""
import os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[name]='1'
os.environ.update(CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1',PYTHONHASHSEED='0')
import hashlib,json,shutil,signal,subprocess,sys,time,traceback
from pathlib import Path
ROOT=Path('/kaggle/working')
INPUT_ROOT=Path('/kaggle/input')
PIN='a1fa3a0d5dd38ce5f2dd71540dedccc118e3ac407b66450c1df759754dbbf163'
BOOTSTRAP_SHA='0b72f1fbd6eeb6c58ed764b1894915f65e195db2b81b4452e81b12ecaab7d7ff'
SOURCE_SHA='dd60e6df82856ddb055d8ad8c8a6399d6e7d318fe242a83a0b196a9574c6be64'
HARD_SECONDS=2100

def sha(path):
    with Path(path).open('rb') as handle:return hashlib.file_digest(handle,'sha256').hexdigest()

def terminate(process):
    if process.poll() is not None:return
    if os.name=='nt':process.terminate()
    else:os.killpg(process.pid,signal.SIGTERM)
    try:process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        if os.name=='nt':process.kill()
        else:os.killpg(process.pid,signal.SIGKILL)
        process.wait()

def run_child(command,log,env,deadline,stage):
    assert time.monotonic()<deadline,'No time remains before '+stage
    with Path(log).open('w') as output:
        process=subprocess.Popen(command,cwd=ROOT,stdout=output,stderr=subprocess.STDOUT,
            env=env,start_new_session=True)
        previous=''
        try:
            while True:
                remaining=deadline-time.monotonic()
                if remaining<=0:raise TimeoutError('R70 deadline reached during '+stage+'; no automatic retry')
                try:
                    code=process.wait(timeout=min(20,remaining));break
                except subprocess.TimeoutExpired:
                    with Path(log).open('rb') as handle:
                        handle.seek(0,2);size=handle.tell();handle.seek(max(0,size-1800))
                        lines=handle.read().decode('utf-8',errors='replace').splitlines()
                    message=' | '.join(line[:250] for line in lines[-3:])
                    if message!=previous:
                        print('R70_PROGRESS',stage,message,flush=True);previous=message
        except BaseException:
            terminate(process);raise
    if code!=0:
        print(Path(log).read_text(errors='replace')[-5000:],flush=True)
        raise RuntimeError(stage+' exit '+str(code))

def validate_complete(root,result,manifest_sha):
    root=Path(root)
    assert result['status']=='COMPLETE_QUERY_ONLY_PARENT_CENSUS','Census incomplete; no success gate'
    assert result['queries']==40 and result['spectra']==137
    assert result['historical_parent_records_verified']==235
    assert result['payload_manifest_sha256']==manifest_sha and result['source_sha256']==SOURCE_SHA
    for name in ('generation_executed','models_loaded','gpu_used','labels_loaded','submission'):
        assert result[name] is False,name
    assert {'r70_analogs.jsonl','r70_census.json'}<=set(result['files'])
    for name,digest in result['files'].items():
        path=Path(name)
        assert not path.is_absolute() and '..' not in path.parts
        assert sha(root/path)==digest,name

def main():
    started=time.monotonic();deadline=started+HARD_SECONDS
    matches=[p for p in INPUT_ROOT.rglob('r70_manifest.json') if sha(p)==PIN]
    assert len(matches)==1,'Require exactly one pinned R70 payload'
    marker=matches[0];manifest=json.loads(marker.read_text())
    assert manifest['experiment']=='R70_PARENT_FEASIBILITY_CENSUS'
    assert manifest['n_queries']==40 and manifest['n_spectra']==137
    assert manifest['private'] is True and manifest['submission'] is False
    assert manifest['models_loaded'] is False and manifest['labels_uploaded'] is False
    assert manifest['query_truth_mapping_uploaded'] is False
    payload=ROOT/'r70_payload';payload.mkdir(exist_ok=False)
    for name,digest in manifest['files'].items():
        assert Path(name).name==name and sha(marker.parent/name)==digest,name
        shutil.copyfile(marker.parent/name,payload/name)
    shutil.copyfile(marker,payload/'r70_manifest.json')
    assert sha(payload/'rdkit_bootstrap.py')==BOOTSTRAP_SHA
    env={**os.environ,'PYTHONPATH':str(payload)+os.pathsep+os.environ.get('PYTHONPATH',''),
        'CUDA_VISIBLE_DEVICES':'','R68_PAYLOAD':str(payload),'R68_MASK_AUDIT_DIR':str(ROOT/'r70_outputs')}
    # Exact official-cell bootstrap uses only the attached wheel when needed.
    run_child([sys.executable,'-B',str(payload/'rdkit_bootstrap.py')],ROOT/'r70_bootstrap.log',
        env,min(deadline,time.monotonic()+180),'OFFICIAL_RDKIT_BOOTSTRAP')
    remaining=deadline-time.monotonic()-30
    assert remaining>0,'No census budget remains after setup'
    budget=min(1800,remaining)
    output=ROOT/'r70_outputs';assert not output.exists(),'Refuse stale census outputs'
    run_child([sys.executable,'-B','-u',str(payload/'census_runner.py'),'--payload',str(payload),
        '--input-root',str(INPUT_ROOT),'--output-root',str(output),'--max-seconds',str(budget)],
        ROOT/'r70_census.log',env,deadline,'PARENT_FEASIBILITY_CENSUS')
    complete=output/'r70_complete.json';result=json.loads(complete.read_text())
    validate_complete(output,result,PIN)
    receipt=dict(status='COMPLETE_VALIDATED_R70_CPU_CENSUS',queries=40,spectra=137,
        historical_parent_records_verified=235,payload_manifest_sha256=PIN,
        runner_sha256=sha(payload/'census_runner.py'),bootstrap_sha256=BOOTSTRAP_SHA,
        complete_path=str(complete.relative_to(ROOT)),complete_sha256=sha(complete),
        elapsed_seconds=time.monotonic()-started,runner_budget_seconds=budget,
        hard_timeout_seconds=HARD_SECONDS,cpu_threads=1,models_loaded=False,gpu_used=False,
        labels_loaded=False,generation_executed=False,submission=False,
        scientific_accuracy_evaluated=False,research_only=True)
    (ROOT/'r70_wrapper_complete.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print('R70_COMPLETE',json.dumps(receipt),flush=True)

if __name__=='__main__':
    try:main()
    except Exception:
        error=traceback.format_exc()
        (ROOT/'r70_failure.json').write_text(json.dumps(dict(error=error,models_loaded=False,gpu_used=False,submission=False),indent=2))
        print(error,flush=True);raise
