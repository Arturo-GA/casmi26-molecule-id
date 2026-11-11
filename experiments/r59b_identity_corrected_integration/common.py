import os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[name]='1'
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import sys,time,sqlite3,importlib.util
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'experiments/r49_tims_public_reliability'))
from r49_common import read,save,sha,utc,loadz,disk,GPU,CPU
import numpy as np
R58=ROOT/'experiments/r58_two_stage_pubchem';R48=ROOT/'experiments/r48_public_base_transfer'
R10=ROOT/'experiments/r10_r8_confirmation_0479_gpu';R37=ROOT/'experiments/r37_strong_base_transfer'
PUBLIC=R48/'cache/public_bundle';LONG=R48/'cache/public0480/ours_bundle'
ARMS=('C0','B1','Cmass','Cperm')
os.environ['CUDA_CACHE_PATH']=str(HERE/'cache/cuda')

def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);obj=importlib.util.module_from_spec(spec);spec.loader.exec_module(obj);return obj

def state(stage,**kw):
    p=HERE/'state.json';s=read(p) if p.exists() else dict(experiment='R59B',created_utc=utc())
    s.update(stage=stage,updated_utc=utc(),pid=os.getpid(),**kw);save(p,s)

def fused_order(raw,base_n,protected):
    """No fitted parameter. Raw shape2xcandidates, original25 come first."""
    assert raw.shape[0]==2 and raw.shape[1]>=base_n and base_n==25
    if protected:return np.arange(base_n,dtype=int)
    neural=((raw-raw.mean(axis=1,keepdims=True))/np.maximum(raw.std(axis=1,keepdims=True),1e-6)).mean(axis=0)
    nr=np.empty(len(neural),int);nr[np.argsort(-neural,kind='stable')]=np.arange(1,len(neural)+1)
    prior=np.zeros(len(neural));prior[:base_n]=1/(3+np.arange(1,base_n+1))
    combined=prior+.75/(3+nr)
    order=np.argsort(-combined,kind='stable')
    return np.r_[0,order[order!=0]][:25]

def bootstrap(values,groups):
    keys,inv,counts=np.unique(np.asarray(groups,dtype=str),return_inverse=True,return_counts=True)
    sums=np.zeros((len(keys),values.shape[1]));np.add.at(sums,inv,values)
    rng=np.random.default_rng(59059);draws=[]
    for _ in range(50):
        ix=rng.integers(len(keys),size=(100,len(keys)))
        draws.append(sums[ix].sum(axis=1)/counts[ix].sum(axis=1)[:,None])
    return np.quantile(np.concatenate(draws),[.025,.975],axis=0).T
