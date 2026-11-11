import os
for _var in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[_var]='1'
os.environ['PYTHONDONTWRITEBYTECODE']='1'
from pathlib import Path
import sys,json,hashlib,time,shutil
from datetime import datetime,timezone
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
R32=ROOT/'experiments/r32_representation_foundation'
R34=ROOT/'experiments/r34_structural_finetuning'
R35=ROOT/'experiments/r35_open_retrieval'
LAMBDAS=(0.,.125,.25,.5,1.,2.,4.,8.,16.)
ARMS=('spectral_counts','acquisition_counts','scratch_counts','mass_distance')
SIMPLE_ORDER=('baseline','mass_distance','acquisition_counts','scratch_counts','spectral_counts')
MODEL_FOR={'spectral_counts':'pretrained','acquisition_counts':'acquisition','scratch_counts':'scratch'}
ELEMENTS=(5,6,7,8,9,14,15,16,17,34,35,53)
METRICS=('mrr25','top1','top3','recall25','recall100','recall1000','operational_top1')
SEED=36036
def utc():return datetime.now(timezone.utc).isoformat()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def save(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(v,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf8');os.replace(tmp,p)
def state(stage,**kw):
    p=HERE/'state.json';s=read(p) if p.exists() else dict(experiment='R36',created_utc=utc())
    s.update(stage=stage,updated_utc=utc(),**kw);save(p,s)
def log(event,**kw):print(json.dumps(dict(utc=utc(),event=event,**kw),ensure_ascii=False),flush=True)
def disk():
    free=shutil.disk_usage(ROOT).free/1024**3;assert free>=20,'Preserve20GiB';return free
def prediction_path(panel,arm,kind='properties'):
    tag='best_internal' if panel=='development' else ('epoch07' if arm=='acquisition' else 'epoch08')
    return R34/f'evaluation/{panel}/{tag}_{arm}_{kind}.npy'
def prediction_manifest(panel,arm):
    p=prediction_path(panel,arm);return p.parent/(p.name.split('_'+arm+'_')[0]+'.json')
