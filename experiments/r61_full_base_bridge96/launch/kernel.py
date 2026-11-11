"""Private full-base R61 technical fixture. No training, labels or submission API."""
import os
for n in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[n]='1'
os.environ['PYTHONDONTWRITEBYTECODE']='1';os.environ['PYTHONUNBUFFERED']='1'
os.environ['PYTHONHASHSEED']='0';os.environ['MPLBACKEND']='Agg'
import hashlib,json,shutil,signal,subprocess,sys,time,traceback
from pathlib import Path
ROOT=Path('/kaggle/working');PIN='fba5fda119e35af7c49fd3d60c53f52e747ddf327077b32b2e878b6776124a75'
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()
def main():
    start=time.monotonic()
    markers=[p for p in Path('/kaggle/input').rglob('launch_manifest.json') if sha(p)==PIN]
    assert len(markers)==1,'Expected one pinned R61 payload'
    marker=markers[0];manifest=json.loads(marker.read_text());assert manifest['experiment']=='R61-FULL-0480-MASKED-BRIDGE96'
    payload=ROOT/'r61_payload';payload.mkdir(exist_ok=False)
    for name,digest in manifest['files'].items():
        assert Path(name).name==name and sha(marker.parent/name)==digest,name
        shutil.copyfile(marker.parent/name,payload/name)
    shutil.copyfile(marker,payload/'launch_manifest.json')
    os.environ['PYTHONPATH']=str(payload)+os.pathsep+os.environ.get('PYTHONPATH','')
    os.environ['R61_PAYLOAD']=str(payload);os.environ['R61_AUDIT_DIR']=str(ROOT)
    model_candidates=[p for p in Path('/kaggle/input').rglob('final_model.pt') if (p.parent/'config_used.json').exists() and sha(p)==manifest['second_model_sha256']]
    assert len(model_candidates)==1,'Missing pinned second scorer: no expensive work permitted'
    import pandas as pd,torch
    torch.set_num_threads(1);assert torch.cuda.is_available()
    queries=pd.read_parquet(payload/'queries.parquet');sample=pd.read_csv(payload/'sample.csv',dtype=str,keep_default_na=False)
    assert len(sample)==manifest['n_queries'] and sample.molecule_id.is_unique and sample.smiles.eq('').all()
    assert queries.molecule_id.nunique()==manifest['n_queries'] and set(queries.molecule_id)==set(sample.molecule_id) and len(queries)==manifest['n_spectra']
    assert list(queries.columns)==manifest['query_columns'] and not {'smiles','formula','key','identity_group'}&set(queries.columns)
    preflight=dict(status='PASS',payload_sha256=PIN,queries=manifest['n_queries'],spectra=manifest['n_spectra'],cuda=torch.cuda.get_device_name(0),cpu_threads=1,
        labels_for_scoring_uploaded=False,reference_exclusion_only=True,private=True,submission=False)
    (ROOT/'r61_remote_preflight.json').write_text(json.dumps(preflight,indent=2));print('R61_PREFLIGHT',json.dumps(preflight),flush=True)
    logpath=ROOT/'r61_full_base.log'
    with logpath.open('w') as out:
        p=subprocess.Popen([sys.executable,'-u',str(payload/'public_adapter.py'),str(payload)],cwd=ROOT,
            stdout=out,stderr=subprocess.STDOUT,env=os.environ.copy(),start_new_session=True)
        previous=''
        try:
            while True:
                try:code=p.wait(timeout=30);break
                except subprocess.TimeoutExpired:
                    elapsed=time.monotonic()-start
                    if elapsed>=12000:raise TimeoutError('R61 technical hard budget12000s exceeded; no retry')
                    with logpath.open('rb') as f:
                        f.seek(0,2);size=f.tell();f.seek(max(0,size-2400));tail=f.read().decode('utf-8',errors='replace')
                    lines=[s[:300] for s in tail.splitlines() if s.strip()];new=' | '.join(lines[-3:])
                    if new!=previous:print('R61_PROGRESS',round(elapsed/60,1),new,flush=True);previous=new
        except BaseException:
            if p.poll() is None:
                os.killpg(p.pid,signal.SIGTERM)
                try:p.wait(timeout=10)
                except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait()
            raise
    assert code==0,'Full pipeline exit'+str(code)
    result=json.loads((ROOT/'r61_runtime_integrity.json').read_text());assert result['status']=='PASS_TECHNICAL_ONLY'
    outputs=['r61_runtime_integrity.json','r61_baseline_0480_masked.csv','r61_candidate_context.json',
        'neural_candidate_features.parquet','neural_public.parquet','neural_ours.parquet',
        'r61_reference_main.json','r61_reference_engine2.json','v43_execution_receipt.json',
        'frozen_candidate_evidence.parquet','effective_query_spectra.parquet','outsider_evidence.parquet',
        'outsider_neural_features.parquet','e004_candidate_inputs.json','submission_baseline0465.csv',
        'v43_mounted_input_hashes.json']
    report=dict(status='COMPLETE_TECHNICAL_ONLY',elapsed_seconds=time.monotonic()-start,
        files={name:sha(ROOT/name) for name in outputs},trained=False,new_submission=False)
    (ROOT/'r61_complete.json').write_text(json.dumps(report,indent=2));print('R61_COMPLETE',json.dumps(report),flush=True)
if __name__=='__main__':
    try:main()
    except Exception:
        error=traceback.format_exc();(ROOT/'r61_failure.json').write_text(json.dumps(dict(error=error),indent=2));print(error,flush=True);raise
