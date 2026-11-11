"""Package a CPU-only, query-window audit using the existing private R68v2 input."""
import hashlib
import json
from pathlib import Path
from datetime import datetime, timezone

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / 'cpu_pubchem_preflight'
DATASET_PIN = '9bcb1446571ec9fc7ed35f723186614128ae33a1246652d9cf721e805068966f'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    assert not (OUT / 'BUILD.json').exists(), 'Do not replace a frozen diagnostic'
    source = HERE / 'pubchem_catalogue_preflight.py'
    assert source.is_file()
    compile(source.read_text(encoding='utf-8'), source.name, 'exec')
    bootstrap = ROOT / 'research/r67_class3_generation_audit/source0480/frozen/cell_02.py'
    sources = {'pubchem_catalogue_preflight.py': source.read_text(encoding='utf-8'),
               'rdkit_bootstrap.py': bootstrap.read_text(encoding='utf-8')}
    header = 'SOURCES = ' + repr(sources) + '\n'
    script = header + '''
import os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
os.environ.update(CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1',PYTHONHASHSEED='0',PYTHONUNBUFFERED='1')
import hashlib,json,subprocess,sys,time,traceback
from pathlib import Path
ROOT=Path('/kaggle/working')
PIN='__DATASET_PIN__'
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    start=time.monotonic()
    matches=[p for p in Path('/kaggle/input').rglob('launch_manifest.json') if sha(p)==PIN]
    assert len(matches)==1,'Require the existing pinned private R68v2 payload'
    marker=matches[0]; manifest=json.loads(marker.read_text())
    assert manifest['n_queries']==20 and manifest['labels_for_scoring_uploaded'] is False
    payload=ROOT/'audit_payload';payload.mkdir(exist_ok=False)
    import shutil
    needed=('queries.parquet','sample.csv','reference_mask.json','reference_identity_lookup.parquet',
            'metric_key.py','component_mask.py','safe_manifest.json','public_0480.ipynb')
    for name in needed:
        assert sha(marker.parent/name)==manifest['files'][name],name
        shutil.copyfile(marker.parent/name,payload/name)
    shutil.copyfile(marker,payload/'launch_manifest.json')
    for name,source in SOURCES.items():
        (ROOT/name).write_text(source,encoding='utf-8')
    env={**os.environ,'PYTHONPATH':str(payload)}
    subprocess.run([sys.executable,str(ROOT/'rdkit_bootstrap.py')],check=True,env=env,timeout=180)
    log=ROOT/'r68_cpu_preflight.log'
    with log.open('w') as handle:
        process=subprocess.Popen([sys.executable,'-u',str(ROOT/'pubchem_catalogue_preflight.py'),
            '--payload',str(payload),'--input-root','/kaggle/input','--output-root',str(ROOT),
            '--max-seconds','1050'],
            stdout=handle,stderr=subprocess.STDOUT,env=env)
        child_start=time.monotonic()
        try:
            while True:
                try:code=process.wait(timeout=20);break
                except subprocess.TimeoutExpired:
                    elapsed=time.monotonic()-child_start
                    if elapsed>1200:raise TimeoutError('CPU diagnostic hard limit20min')
                    with log.open('rb') as read:
                        read.seek(0,2);size=read.tell();read.seek(max(0,size-2000))
                        tail=read.read().decode('utf-8',errors='replace').splitlines()
                    progress=[line for line in tail if line.startswith('PUBCHEM_WINDOW_DIAG')]
                    print('CPU_PROGRESS',round(elapsed/60,1),'min',progress[-1] if progress else 'Reading catalogue windows',flush=True)
        finally:
            if process.poll() is None:process.kill();process.wait()
    assert code==0,'Diagnostic failed; inspect r68_cpu_preflight.log'
    receipt=dict(status='CPU_DIAGNOSTIC_PROCESS_COMPLETE',elapsed_seconds=time.monotonic()-start,
        source_sha256={n:sha(ROOT/n) for n in SOURCES},payload_manifest_sha256=PIN,
        gpu_used=False,models_loaded=False,labels_loaded=False,submission=False,
        files={p.name:sha(p) for p in ROOT.iterdir() if p.is_file() and p.name not in SOURCES})
    (ROOT/'r68_cpu_complete.json').write_text(json.dumps(receipt,indent=2))
    print(json.dumps(receipt),flush=True)
if __name__=='__main__':
    try:main()
    except Exception:
        error=traceback.format_exc()
        (ROOT/'r68_cpu_failure.json').write_text(json.dumps(dict(error=error),indent=2))
        print(error,flush=True);raise
'''
    script = script.replace('__DATASET_PIN__', DATASET_PIN)
    compile(script, 'kernel.py', 'exec')
    launch = OUT / 'launch'; launch.mkdir(parents=True, exist_ok=True)
    (launch/'kernel.py').write_text(script, encoding='utf-8')
    meta = json.loads((HERE/'revisions/v2/launch/baseline_observer/kernel-metadata.json').read_text())
    meta.update(id='jarturo/casmi26-r68-pubchem-input-audit', title='CASMI26 R68 PubChem Input Audit',
                enable_gpu=False, enable_tpu=False, enable_internet=False)
    # Only catalogue/source assets, existing query-only private payload and the official wheel.
    meta['dataset_sources']=[d for d in meta['dataset_sources'] if d in (
        'jarturo/casmi26-r68-full-mass-repair-inputs',
        'dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets',
        'dmitriigluzdov/casmi26-pubchem-popularity-prior', 'metric/rdkit-2026-3-3-wheel')]
    meta['competition_sources']=[]
    (launch/'kernel-metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
    receipt=dict(utc=datetime.now(timezone.utc).isoformat(),status='FROZEN_NOT_LAUNCHED',
        ref=meta['id'],gpu=False,internet=False,models_loaded=False,labels_uploaded=False,
        dataset_manifest_sha256=DATASET_PIN,kernel_sha256=sha(launch/'kernel.py'),
        source_sha256={n:hashlib.sha256(v.encode()).hexdigest() for n,v in sources.items()},
        metadata_sha256=sha(launch/'kernel-metadata.json'),eta_minutes=[5,15],timeout_minutes=20)
    (OUT/'BUILD.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt,indent=2))


if __name__=='__main__':main()
