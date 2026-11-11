"""No leakage, symmetry, and weighting contracts before real evaluation."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[k]='1'
import hashlib,json,sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
from noise import template,score,CENTERS
def spec(m,i):
    a=np.array(i,float);return np.array(m,float),a/a.sum()
def main():
    meta=dict(pair_id='fixture',ingest_lib='synthetic',instrument_type='fixture',adduct='[M+H]+',ce_key=20.)
    model=dict(centers=CENTERS.tolist(),curves={'source:synthetic':dict(variance=[.002]*len(CENTERS))})
    a=[spec([50,100,150],[.6,.3,.1]),spec([50.001,100.001,150.001],[.55,.35,.1])]
    b=[spec([50,100,180],[.1,.25,.65]),spec([50.001,100.001,180.001],[.15,.2,.65])]
    q=spec([50.002,100.002,150.002],[.58,.32,.1]);t=template(a,b,model,meta)
    reverse=template(b,a,model,meta);first,_=score(t,q);second,_=score(reverse,q)
    # Count shared bins numerically: a boolean dot product would lose that count.
    for name in first:assert first[name]>0,name;np.testing.assert_allclose(first[name],-second[name],atol=1e-12)
    snapshot={k:v.copy() for k,v in t['weights'].items()};centers=t['centers'].copy()
    score(t,spec([12,14,400],[.1,.1,.8]))
    np.testing.assert_array_equal(centers,t['centers'])
    for k,w in t['weights'].items():
        np.testing.assert_array_equal(snapshot[k],w);assert np.all((w>=.25)&(w<=4))
    identical=template(a,a,model,meta);same,_=score(identical,q);assert all(abs(v)<1e-12 for v in same.values())
    np.testing.assert_array_equal(np.sort(t['weights']['soft_noise_l1']),np.sort(t['weights']['shuffled_weights_l1']))
    # Query mass outside the grid cannot alter the reference mask or weights.
    assert len(t['centers'])==4
    out=dict(status='PASS_SYNTHETIC_CONTRACTS',methods=list(first),noise_sha256=hashlib.sha256((HERE/'noise.py').read_bytes()).hexdigest(),
        checks=['all methods prefer exact-like reference','candidate-swap antisymmetry','identical candidate tie','query cannot change weights or grid',
                'positive bounded weights','shuffled control preserves weight distribution'])
    (HERE/'results/contracts.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
if __name__=='__main__':main()
