import os
for _name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[_name] = '1'
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
from pathlib import Path
import sys, json, hashlib, time, shutil
from datetime import datetime, timezone
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
R32 = ROOT/'experiments/r32_representation_foundation'
R34 = ROOT/'experiments/r34_structural_finetuning'
PROBE = ROOT/'experiments/r33_structural_probe'
TRAIN_KEYS = ROOT/'experiments/b0_e00_metric_key/results/metric_keys.parquet'
COCONUT = ROOT/'data/external/coconut/coconut_structures.parquet'
ARMS = ('pretrained','scratch','acquisition','frequency_prior','mass_only')
CATALOGS = ('union','coconut')
PPMS = (10,20,30)
SEED = 35035
def utc(): return datetime.now(timezone.utc).isoformat()
def read(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''): h.update(b)
    return h.hexdigest()
def save(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(x,indent=2,allow_nan=False,ensure_ascii=False),encoding='utf8');os.replace(tmp,p)
def state(stage,**kw):
    p=HERE/'state.json';s=read(p) if p.exists() else dict(experiment='R35',created_utc=utc())
    s.update(stage=stage,updated_utc=utc(),**kw);save(p,s)
def disk():
    free=shutil.disk_usage(ROOT).free/1024**3
    assert free>=20, 'Preserve20GiB free disk'
    return free
def prediction_path(panel,arm):
    tag='best_internal' if panel=='development' else ('epoch07' if arm=='acquisition' else 'epoch08')
    return R34/f'evaluation/{panel}/{tag}_{arm}_logits.npy'
def prediction_manifest(panel,arm):
    p=prediction_path(panel,arm);return p.parent/(p.name.split('_'+arm+'_')[0]+'.json')
def log(event,**kw): print(json.dumps(dict(utc=utc(),event=event,**kw),ensure_ascii=False),flush=True)
