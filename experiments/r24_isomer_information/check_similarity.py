"""Meaningful analytical fixtures before evaluating molecules."""
import os,sys,json,hashlib
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
sys.path.insert(0,str(Path(__file__).resolve().parent))
from similarity import match_scores,ranking_metrics

def main():
    tests=[]
    mz=np.array([100.,150.,200.]);it=np.array([.2,.3,.5])
    got=match_scores(mz,it,mz,it);np.testing.assert_allclose(got,np.ones(4),atol=1e-12);tests.append('identical spectra all scores one')
    got=match_scores(mz,it,mz+10,it);np.testing.assert_allclose(got,np.zeros(4),atol=1e-12);tests.append('disjoint spectra all scores zero')
    assert match_scores(mz,it,mz+.004,it)[0]>.999999
    assert match_scores(mz,it,mz+.006,it)[0]<1e-12
    assert match_scores(np.array([1500.]),np.array([1.]),np.array([1500.007]),np.array([1.]))[0]==1.
    tests.append('absolute and ppm matching tolerances')
    np.testing.assert_allclose(ranking_metrics(np.array([1.,1.]),0),[.5,.5,.75]);tests.append('fair tie handling')
    np.testing.assert_allclose(ranking_metrics(np.array([.8,.2]),0),[1.,1.,1.]);tests.append('correct ranking')
    np.testing.assert_allclose(ranking_metrics(np.array([.2,.8]),0),[0.,0.,.5]);tests.append('incorrect ranking')
    rng=np.random.default_rng(24002);worst=0.
    for _ in range(100):
        am=np.sort(rng.uniform(50,500,50));bm=np.sort(np.r_[am[:20]+rng.uniform(-.004,.004,20),rng.uniform(50,500,30)])
        ai=rng.uniform(.01,1,len(am));ai/=ai.sum();bi=rng.uniform(.01,1,len(bm));bi/=bi.sum()
        direct=match_scores(am,ai,bm,bi);reverse=match_scores(bm,bi,am,ai)
        np.testing.assert_allclose(direct,reverse,atol=1e-12)
        valid=np.abs(am[:,None]-bm[None,:])<=np.maximum(.005,5e-6*np.maximum(am[:,None],bm[None,:]))
        matrix=np.sqrt(ai[:,None]*bi[None,:])*valid
        rr,cc=linear_sum_assignment(-matrix);optimal=float(matrix[rr,cc].sum());worst=max(worst,optimal-direct[0])
        assert optimal+1e-12>=direct[0]
    tests+=['100 randomized symmetry checks','greedy bounded by optimal assignment']
    out={'status':'PASS_ANALYTICAL_FIXTURES','tests':tests,'random_cases':100,'largest_optimal_minus_greedy':worst,
         'similarity_sha256':hashlib.sha256((Path(__file__).parent/'similarity.py').read_bytes()).hexdigest()}
    (Path(__file__).parent/'results/similarity_checks.json').write_text(json.dumps(out,indent=2))
    print(json.dumps(out,indent=2))
if __name__=='__main__':main()
