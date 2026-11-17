"""Build the private CPU notebook from the reviewed portable runner."""
import base64,hashlib,json
from pathlib import Path
HERE=Path(__file__).resolve().parent
DATA=HERE.parent/'data/kaggle_portable/dataset'
runner=(HERE/'portable_census.py').read_bytes()
runner_sha=hashlib.sha256(runner).hexdigest()
manifest_sha=hashlib.sha256((DATA/'MANIFEST.json').read_bytes()).hexdigest()
encoded=base64.b64encode(runner).decode('ascii')
source='''import os,time,sys,json,hashlib,subprocess,resource,base64
from pathlib import Path
BOOT_CPU0=time.process_time()
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','ARROW_NUM_THREADS'):
    os.environ[key]='1'
allowed=os.sched_getaffinity(0);os.sched_setaffinity(0,{min(allowed)})
EXPECTED_MANIFEST=__MANIFEST__
RUNNER_SHA=__RUNNER_SHA__
WORK=Path('/kaggle/working');OUT=WORK/'curator_output';OUT.mkdir(exist_ok=True)
matches=[p for p in Path('/kaggle/input').rglob('MANIFEST.json') if hashlib.sha256(p.read_bytes()).hexdigest()==EXPECTED_MANIFEST]
assert len(matches)==1,'Exact private package manifest not found'
INPUT=matches[0].parent
from packaging.utils import parse_wheel_filename
from packaging.tags import sys_tags
tags=set(sys_tags());wheels=[]
for p in Path('/kaggle/input').rglob('*.whl'):
    try:name,version,_,wheel_tags=parse_wheel_filename(p.name)
    except Exception:continue
    if str(name)=='rdkit' and str(version)=='2026.3.3' and tags&wheel_tags:wheels.append(p)
assert len(wheels)==1,'Exactly one compatible pinned RDKit wheel required'
pin=WORK/'rdkit_pin'
with (OUT/'offline_wheel_install.log').open('w') as log:
    subprocess.run([sys.executable,'-m','pip','install','--no-index','--no-deps','--no-compile','--target',str(pin),str(wheels[0])],stdout=log,stderr=subprocess.STDOUT,check=True)
runner=base64.b64decode(__RUNNER__)
assert hashlib.sha256(runner).hexdigest()==RUNNER_SHA
runner_path=WORK/'portable_census.py';runner_path.write_bytes(runner)
env=dict(os.environ)
env['PYTHONPATH']=str(pin)+os.pathsep+str(INPUT)+os.pathsep+env.get('PYTHONPATH','')
r=resource.getrusage(resource.RUSAGE_CHILDREN)
bootstrap_cpu=time.process_time()-BOOT_CPU0+r.ru_utime+r.ru_stime
env['BOOTSTRAP_CPU_SECONDS']=str(bootstrap_cpu)
launch={'manifest_sha256':EXPECTED_MANIFEST,'runner_sha256':RUNNER_SHA,'rdkit_wheel_sha256':hashlib.sha256(wheels[0].read_bytes()).hexdigest(),
        'bootstrap_cpu_seconds':bootstrap_cpu,'cpu_affinity':sorted(os.sched_getaffinity(0)),'GPU_requested':False,'internet_required':False}
(OUT/'KAGGLE_LAUNCH.json').write_text(json.dumps(launch,indent=2))
print(json.dumps({'stage':'private_cpu_canonical_audit_started','required_rows':257924,'gpu':False,'runner_sha256':RUNNER_SHA}),flush=True)
with (OUT/'canonical_worker.log').open('w',buffering=1) as log:
    proc=subprocess.run([sys.executable,'-B','-u',str(runner_path),str(INPUT),str(OUT)],env=env,stdout=log,stderr=subprocess.STDOUT,check=False)
completion={'stage':'private_cpu_canonical_audit_ended','exit_code':proc.returncode,'output_directory':str(OUT)}
(OUT/'KAGGLE_COMPLETION.json').write_text(json.dumps(completion,indent=2))
print(json.dumps(completion),flush=True)
assert proc.returncode==0,'Private audit ended incompletely; checkpoint and logs retained'
'''.replace('__MANIFEST__',repr(manifest_sha)).replace('__RUNNER_SHA__',repr(runner_sha)).replace('__RUNNER__',repr(encoded))
nb={'nbformat':4,'nbformat_minor':5,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python'}},
    'cells':[{'cell_type':'markdown','metadata':{},'source':['Private operational catalogue audit. CPU only; no model training or predictions. All prescribed rows remain in scope.']},
             {'cell_type':'code','metadata':{},'execution_count':None,'outputs':[],'source':source.splitlines(keepends=True)}]}
path=HERE/'kernel/audit.ipynb';path.write_text(json.dumps(nb,indent=1)+'\n',encoding='utf-8')
result={'runner_sha256':runner_sha,'manifest_sha256':manifest_sha,'notebook_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
        'metadata_sha256':hashlib.sha256((path.parent/'kernel-metadata.json').read_bytes()).hexdigest(),'private':True,'GPU':False}
(HERE/'KERNEL_BUILD.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
print(json.dumps(result))
