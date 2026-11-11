import os
for n in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[n]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['PYTHONDONTWRITEBYTECODE']='1'
import sys,json,time,hashlib,shutil,sqlite3,importlib.util
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
R59=ROOT/'experiments/r59_public_retrieval_integration'
R58=ROOT/'experiments/r58_two_stage_pubchem'
R48=ROOT/'experiments/r48_public_base_transfer'
R10=ROOT/'experiments/r10_r8_confirmation_0479_gpu'
ARMS=('fp_mass16','fp','coarse','frequency','mass','acquisition','scratch','permuted','acquisition_mass16','permuted_mass16')
def utc():return datetime.now(timezone.utc).isoformat()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def save(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    for i in range(20):
        try:os.replace(tmp,p);return
        except PermissionError:
            if i==19:raise
            time.sleep(.1)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def loadz(p):
    with np.load(p,allow_pickle=False) as z:return {k:z[k] for k in z.files}
def readonly_db(p):return sqlite3.connect(f'file:{Path(p).as_posix()}?mode=ro',uri=True)
def module(name,p):
    spec=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def disk():
    free=shutil.disk_usage(ROOT).free/1024**3
    assert free>=20,('disk guard',free)
    return free
def state(stage,**kw):
    path=HERE/'state.json';s=read(path) if path.exists() else dict(experiment='R60',created_utc=utc())
    s.update(stage=stage,updated_utc=utc(),pid=os.getpid(),**kw);save(path,s)
def verify():
    for name,h in read(HERE/'RUN_FREEZE.json')['files'].items():assert sha(ROOT/name)==h,name

class IdentityCache:
    def __init__(self):
        self.path=HERE/'cache/raw_identity.sqlite';self.path.parent.mkdir(exist_ok=True)
        self.db=sqlite3.connect(self.path)
        self.db.execute('CREATE TABLE IF NOT EXISTS identity(smiles TEXT PRIMARY KEY,metric_key TEXT,canonical_smiles TEXT,formula TEXT,mass REAL,fp BLOB)')
        self.features=module('r60_features',R48/'cache/public_bundle/features.py')
        self.new=0
    def get(self,smiles):
        row=self.db.execute('SELECT metric_key,canonical_smiles,formula,mass,fp FROM identity WHERE smiles=?',(smiles,)).fetchone()
        if row is None:
            key,canonical,formula,mass,fp=self.features.structure(smiles,2048)
            assert key and len(key)==14 and len(fp)==2048
            row=(key,canonical,formula,float(mass),np.packbits(fp).tobytes())
            self.db.execute('INSERT INTO identity VALUES (?,?,?,?,?,?)',(smiles,*row));self.new+=1
        return row
    def commit(self):self.db.commit()
    def close(self):self.commit();self.db.close()
