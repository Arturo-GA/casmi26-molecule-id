import os
for n in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[n]='1'
import json,hashlib,time,sys,shutil
from pathlib import Path
from datetime import datetime,timezone
import numpy as np,pandas as pd,pyarrow as pa
pa.set_cpu_count(1);pa.set_io_thread_count(1)
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
R32=ROOT/'experiments/r32_representation_foundation';R34=ROOT/'experiments/r34_structural_finetuning';R35=ROOT/'experiments/r35_open_retrieval';R36=ROOT/'experiments/r36_composition_reranking';R37=ROOT/'experiments/r37_strong_base_transfer'
RECIPES=('loglikelihood_mass','cosine_mass','tanimoto_mass','loglikelihood','cosine','tanimoto')
METRICS=('mrr25','top1','top3','recall25')
def utc():return datetime.now(timezone.utc).isoformat()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def save(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8');os.replace(t,p)
def log(event,**kw):
    v=dict(event=event,utc=utc());v.update(kw);print(json.dumps(v,ensure_ascii=False),flush=True)
def state(stage,**kw):
    p=HERE/'state.json';v=read(p) if p.exists() else dict(experiment='R43',created_utc=utc());v.update(stage=stage,updated_utc=utc(),**kw);save(p,v)
def loadz(p):
    with np.load(p,allow_pickle=False) as z:return {k:z[k] for k in z.files}
def groupmax(raw,keys):
    u,inv=np.unique(keys,return_inverse=True);out=np.full((len(u),raw.shape[1]),-np.inf);np.maximum.at(out,inv,raw);return u,out
def raw_readouts(bits,logits,keys,reference_scale):
    x=np.asarray(bits,float);l=np.asarray(logits,float);p=1/(1+np.exp(-np.clip(l,-60,60)));count=x.sum(1)
    dot=x@l;overlap=x@p
    cosine=overlap/np.sqrt(np.maximum(count*(p@p),1e-20))
    tanimoto=overlap/np.maximum(count+p.sum()-overlap,1e-20)
    out={'loglikelihood':dot}
    for name,v in [('cosine',cosine),('tanimoto',tanimoto)]:
        _,g=groupmax(v[:,None],keys);spread=float(np.quantile(g[:,0],.75)-np.quantile(g[:,0],.25)) if len(g)>1 else 1.
        # Scale using candidates only. Keep the reference score's numeric tie units.
        if spread<1e-12:spread=1.
        out[name]=v*(reference_scale/spread)
    return out
def all_readouts(bits,logits,keys,reference_scale,mass_penalty):
    raw=raw_readouts(bits,logits,keys,reference_scale)
    matrix=np.column_stack([raw[name.removesuffix('_mass')]-16*reference_scale*mass_penalty if name.endswith('_mass') else raw[name] for name in RECIPES])
    return groupmax(matrix,keys)
def metric(scores,target):
    if target<0:return np.zeros(4)
    s=scores[target];before=np.count_nonzero(scores>s+1e-6);ties=np.count_nonzero(abs(scores-s)<=1e-6);r=np.arange(before+1,before+ties+1,dtype=float)
    return np.array([np.where(r<=25,1/r,0).mean(),(r==1).mean(),(r<=3).mean(),(r<=25).mean()])
def summarize(v):return dict(n=len(v),**{k:float(v[:,j].mean()) if len(v) else None for j,k in enumerate(METRICS)})
def compare(v,b,groups):
    delta=v-b;_,inv,counts=np.unique(groups,return_inverse=True,return_counts=True);sums=np.zeros((len(counts),4));np.add.at(sums,inv,delta)
    rng=np.random.default_rng(43043);draws=[]
    for _ in range(50):
        i=rng.integers(len(counts),size=(100,len(counts)));draws.append(sums[i].sum(1)/counts[i].sum(1)[:,None])
    ci=np.quantile(np.concatenate(draws),[.025,.975],axis=0).T
    return {k:dict(delta=float(delta[:,j].mean()),ci95=ci[j].tolist()) for j,k in enumerate(METRICS)}
def guards(v,b,rare):
    return dict(top1=bool(v[:,1].mean()>=b[:,1].mean()-.01),recall25=bool(v[:,3].mean()>=b[:,3].mean()-.005),
        rare=bool(v[rare,0].mean()>=b[rare,0].mean()-.02) if rare.sum()>=20 else True,rare_applied=int(rare.sum())>=20)
