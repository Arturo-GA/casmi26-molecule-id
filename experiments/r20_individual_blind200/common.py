"""One-core helpers. Selection labels are confined to custodian/evaluation code."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[k]='1'
import collections,ctypes,hashlib,json,re,sys,time
from pathlib import Path
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];OLD=ROOT/'experiments/r19_mixed_blind200'
pa.set_cpu_count(1)
ctypes.windll.kernel32.GetCurrentProcess.restype=ctypes.c_void_p
ctypes.windll.kernel32.SetProcessAffinityMask.argtypes=[ctypes.c_void_p,ctypes.c_size_t]
assert ctypes.windll.kernel32.SetProcessAffinityMask(ctypes.windll.kernel32.GetCurrentProcess(),1)
sys.path.insert(0,str(ROOT/'experiments/r10_r8_confirmation_0479_gpu/upload'))
from pack_helpers import ce,choose_views
AD={'[M+H]+':1.007276466621,'[M-H]-':-1.007276466621,'[M+Na]+':22.989218,'[M+NH4]+':18.033823}
TARGET={'P','B','Si','Se','I'};SOURCES={'gnps','riken','massbank','enveda-180'}
RAW=['ms2_mzs','ms2_normalized_intensities','base_peak_intensity','adduct','ionization_mode','instrument_type','precursor_mz','collision_energy_orig','collision_energy_ev','collision_energy_orig_units']
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def save(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def h(s):return hashlib.sha256(('R20_individual_20261101_v1:'+str(s)).encode()).hexdigest()
def elements(f):return set(re.findall(r'[A-Z][a-z]?',f))
def eligible():
    survey=read(OLD/'survey.json');assert sha(OLD/'sealed/reservoir.json')==survey['reservoir_sha256']
    cat=read(ROOT/'experiments/r6_multiview_transfer_gpu/upload/molecules.json');props={m['key']:m for m in cat}
    old={**read(OLD/'sealed/development_answers.json'),**read(OLD/'sealed/confirmation_answers.json')}
    keys={r['key'] for r in old.values()};formulas={r['formula'] for r in old.values()};scaf={r['scaffold'] for r in old.values()}
    pool=[r for r in read(OLD/'sealed/reservoir.json') if r['key'] not in keys]
    for r in pool:
        m=props[r['key']];r['post_R19_formula_new']=m['formula'] not in formulas;r['post_R19_scaffold_new']=m['scaffold'] not in scaf
    return cat,props,pool,old
