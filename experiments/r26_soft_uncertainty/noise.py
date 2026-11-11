"""Fixed, bounded variance weights; no evaluation query enters calibration."""
import hashlib,json,sys
from pathlib import Path
import numpy as np,pandas as pd
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'r25_discriminative_peak_reliability'))
from rules import build,project,score as original_score,accuracy

EDGES=np.array([0,1e-5,3e-5,1e-4,3e-4,1e-3,3e-3,.01,.03,.1,.3,1.000001])
CENTERS=np.sqrt(np.maximum(EDGES[:-1],2.5e-6)*EDGES[1:])
FLOOR=1e-10

def stratum(meta):
    return json.dumps([meta[k] for k in ('ingest_lib','instrument_type','adduct','ce_key')],ensure_ascii=False,separators=(',',':'))

def observation(spec_a,spec_b,meta):
    t=build([spec_a],[spec_b],meta['group_id']);a=t['pa'];b=t['pb']
    mean=(a+b)/2;var=(a-b)**2/2;bins=np.minimum(np.searchsorted(EDGES,mean,side='right')-1,len(CENTERS)-1)
    out=[]
    for i in range(len(CENTERS)):
        mask=bins==i
        if mask.any():
            out.append(dict(group_id=meta['group_id'],source=meta['ingest_lib'],stratum=stratum(meta),formula=meta['molecular_formula'],
                identity=meta['metric_key'],split=meta['split'],bin=i,n_peaks=int(mask.sum()),mean_intensity=float(mean[mask].mean()),
                variance=float(var[mask].mean())))
    return out

def make_curve(frame):
    # Equalize repeated conditions within identity, then identities within formula.
    means=frame.groupby(['formula','identity','bin']).variance.mean().groupby(['formula','bin']).mean().groupby('bin').mean()
    assert len(means)>=2
    x=np.log(CENTERS[means.index.astype(int)]);y=np.log(np.maximum(means.values,FLOOR))
    curve=np.exp(np.interp(np.log(CENTERS),x,y))
    return dict(variance=curve.tolist(),formulas=frame.formula.nunique(),identities=frame.identity.nunique(),
                observed_bins=means.index.astype(int).tolist(),bin_formula_counts=frame.groupby('bin').formula.nunique().to_dict())

def fit(observations):
    f=observations[observations.split=='fit'].copy();assert len(f)
    model=dict(centers=CENTERS.tolist(),variance_floor=FLOOR,curves={},fitted_formulas=sorted(f.formula.unique().tolist()),
               fitted_identities=sorted(f.identity.unique().tolist()),local_mix=.25,weight_clip=[.25,4.],calibration_only=True)
    for source,g in f.groupby('source'):
        model['curves']['source:'+source]=make_curve(g)
    for key,g in f.groupby('stratum'):
        if g.formula.nunique()>=30:model['curves']['stratum:'+key]=make_curve(g)
    return model

def variance(model,meta,means):
    key='stratum:'+stratum(meta)
    if key not in model['curves']:key='source:'+meta['ingest_lib']
    c=model['curves'][key]
    value=np.exp(np.interp(np.log(np.maximum(means,1e-12)),np.log(model['centers']),np.log(np.maximum(c['variance'],FLOOR))))
    return value,key

def bounded(raw):
    return np.clip(raw/np.median(raw),.25,4.)

def template(ref_a,ref_b,model,meta):
    assert len(ref_a)==len(ref_b)==2
    t=build(ref_a,ref_b,meta['pair_id']);mean=(t['pa']+t['pb'])/2
    prior,key=variance(model,meta,mean)
    local=(t['a'].var(axis=0,ddof=1)+t['b'].var(axis=0,ddof=1))/2
    mixed=.75*prior+.25*local
    t['weights']={'intensity_l1':bounded((mean+1e-4)**-.5),'global_noise_l1':bounded(np.maximum(prior,FLOOR)**-.5),
                  'soft_noise_l1':bounded(np.maximum(mixed,FLOOR)**-.5)}
    rng=np.random.default_rng(int(hashlib.sha256(('R26-weight:'+meta['pair_id']).encode()).hexdigest()[:16],16))
    t['weights']['shuffled_weights_l1']=rng.permutation(t['weights']['soft_noise_l1'])
    t['noise_prior']=prior;t['noise_local']=local;t['noise_curve_key']=key
    return t

def score(t,query):
    old,coverage=original_score(t,query)
    values={k:old[k] for k in ('sqrt_cosine','linear_cosine','l1_all')}
    q,_=project(*query,t['centers']);a=t['pa'];b=t['pb'];difference=np.abs(q-b)-np.abs(q-a)
    values['sqrt_l1']=float((np.abs(np.sqrt(q)-np.sqrt(b))-np.abs(np.sqrt(q)-np.sqrt(a))).sum())
    for name,weights in t['weights'].items():values[name]=float(np.dot(weights,difference))
    presence,unmatched=project(query[0],np.ones(len(query[0])),t['centers']);qp=presence>0
    denominator=np.sqrt(float(qp.sum()+unmatched))
    values['mass_only']=float((np.count_nonzero(qp&(a>0))/np.sqrt((a>0).sum())-np.count_nonzero(qp&(b>0))/np.sqrt((b>0).sum()))/denominator)
    return values,coverage

def permute_query(query,row):
    rng=np.random.default_rng(int(hashlib.sha256(('R26-query:'+str(row)).encode()).hexdigest()[:16],16))
    return query[0],rng.permutation(query[1])
