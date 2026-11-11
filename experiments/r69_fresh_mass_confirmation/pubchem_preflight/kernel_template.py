import os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
os.environ.update(CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1',PYTHONHASHSEED='0',PYTHONUNBUFFERED='1')
import hashlib,json,shutil,subprocess,sys,time,traceback
from pathlib import Path
sys.dont_write_bytecode=True
ROOT=Path('/kaggle/working')
PIN='05d8b54d7a0309401ec08b73400dbc47c9c43d2bdc934f54ce72ecc02245b72d'

def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def main():
    start=time.monotonic()
    matches=[p for p in Path('/kaggle/input').rglob('launch_manifest.json') if sha(p)==PIN]
    assert len(matches)==1,'Require pinned existing R69 producer input; no substitute dataset'
    marker=matches[0];manifest=json.loads(marker.read_text())
    assert manifest['experiment']=='R69_FRESH_MASS_CONFIRMATION' and manifest['n_queries']==40 and manifest['n_spectra']==137
    assert manifest['labels_uploaded'] is False and manifest['query_truth_mapping_uploaded'] is False
    payload=ROOT/'audit_payload';payload.mkdir(exist_ok=False)
    needed=('queries.parquet','sample.csv','reference_mask.json','reference_identity_lookup.parquet',
            'metric_key.py','component_mask.py','safe_manifest.json','public_0480.ipynb')
    for name in needed:
        assert sha(marker.parent/name)==manifest['files'][name],name
        shutil.copyfile(marker.parent/name,payload/name)
    shutil.copyfile(marker,payload/'launch_manifest.json')
    for name,source in SOURCES.items():
        (ROOT/name).write_bytes(source.encode('utf-8'))
        assert sha(ROOT/name)==SOURCE_SHA256[name],name
    parity=json.loads((ROOT/'parser_defer_parity_receipt.json').read_text())
    assert parity['status']=='PASS_EXACT_PUBLIC_PROBE_PARITY' and parity['cases']==44
    assert parity['pubchem_mask_sha256']==sha(ROOT/'pubchem_mask.py')
    env={**os.environ,'PYTHONPATH':str(payload)}
    subprocess.run([sys.executable,'-B',str(ROOT/'rdkit_bootstrap.py')],check=True,env=env,timeout=180)
    command=[sys.executable,'-B','-u',str(ROOT/'diagnostic.py'),'--payload',str(payload),
      '--policy',str(ROOT/'pubchem_mask.py'),'--input-root','/kaggle/input','--output-root',str(ROOT),'--max-seconds','6900']
    if RESUME_REPORT_SHA256:
        command+=['--resume-report',str(ROOT/'prior_checkpoint.json'),'--resume-sha256',RESUME_REPORT_SHA256]
    log=ROOT/'r69_cpu_preflight.log'
    with log.open('w') as handle:
        process=subprocess.Popen(command,stdout=handle,stderr=subprocess.STDOUT,env=env)
        last_progress=0
        try:
            while True:
                try:code=process.wait(timeout=20);break
                except subprocess.TimeoutExpired:
                    elapsed=time.monotonic()-start
                    if elapsed>7200:raise TimeoutError('R69 CPU preflight hard total limit120min')
                    if elapsed-last_progress>=60:
                        with log.open('rb') as read:
                            read.seek(0,2);size=read.tell();read.seek(max(0,size-5000))
                            lines=read.read().decode('utf-8',errors='replace').splitlines()
                        progress=[line for line in lines if line.startswith(('R69_CPU_PROGRESS','R69_WINDOW_COMPLETE','R69_FIRST_UNKEYABLE'))]
                        print('CPU_PROGRESS',round(elapsed/60,1),'min',progress[-1] if progress else 'Validating source and loading catalogue windows',flush=True)
                        last_progress=elapsed
        finally:
            if process.poll() is None:process.kill();process.wait()
    assert code==0,'Unexpected diagnostic failure; inspect r69_cpu_preflight.log; do not launch GPU'
    report_path=ROOT/'r69_pubchem_preflight.json';report=json.loads(report_path.read_text())
    assert report['protocol']=='R69_REAL_CATALOGUE_PREFLIGHT_V1'
    assert report['bindings']['payload_manifest_sha256']==PIN
    assert report['diagnostic_script_sha256']==sha(ROOT/'diagnostic.py')
    if report['status']=='COMPLETE_CPU_DIAGNOSIS':
        assert report['completed_windows']==report['expected_windows']==40 and not report['remaining_indices']
        status='COMPLETE_VALIDATED' if report['validation_gate_passed'] else 'COMPLETE_BLOCKED'
    else:
        assert report['status']=='INCOMPLETE_CPU_DIAGNOSIS' and report['controlled_budget_stop']
        assert report['completed_windows']<40 and not report['validation_gate_passed']
        status='INCOMPLETE_CHECKPOINT'
    receipt=dict(protocol='R69_CPU_PREFLIGHT_WRAPPER_V1',status=status,
      elapsed_seconds=time.monotonic()-start,report=report_path.name,report_sha256=sha(report_path),
      completed_windows=report['completed_windows'],source_sha256=SOURCE_SHA256,
      kernel_sha256=sha(__file__),payload_manifest_sha256=PIN,
      gpu_used=False,models_loaded=False,answers_loaded=False,submission=False,
      research_only=True,public_ranker_provenance_eligibility_not_established=True,
      parser_defer_parity_receipt_sha256=sha(ROOT/'parser_defer_parity_receipt.json'))
    (ROOT/'r69_cpu_complete.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print('R69_CPU_WRAPPER',json.dumps(receipt),flush=True)

if __name__=='__main__':
    try:main()
    except Exception:
        error=traceback.format_exc()
        (ROOT/'r69_cpu_failure.json').write_text(json.dumps(dict(error=error,submission=False,gpu_used=False),indent=2))
        print(error,flush=True);raise
