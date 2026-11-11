"""Small end-to-end fixture. Synthetic pools; no molecule answers inspected."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from r35_common import *
import numpy as np,pandas as pd
import retrieval,analyze

def main():
    fixture=HERE/'checks/synthetic_pipeline'
    assert not fixture.exists(),'Preserve prior fixture; choose explicit new attempt if needed'
    (fixture/'catalogue').mkdir(parents=True);(fixture/'inputs').mkdir()
    rng=np.random.default_rng(SEED+2)
    data=pd.DataFrame(dict(smiles=['CCO','CCN','CCC','CCOC','CCNC'],key=['keyA','keyB','keyA','keyC','keyD'],
        mass=[100.,100.0008,100.,500.,900.],source=[1,2,2,3,1]))
    bits=rng.integers(0,2,size=(5,4096),dtype=np.uint8);np.save(fixture/'catalogue/fingerprints.npy',np.packbits(bits,axis=1))
    data.to_parquet(fixture/'catalogue/representations.parquet',index=False)
    save(fixture/'catalogue/manifest.json',dict(files={p.name:sha(p) for p in (fixture/'catalogue').iterdir()}))
    prec=np.array([[101.007276,101.007276],[501.,501.],[51.,51.]])
    neutral=np.array([[100.,100.],[500.,500.],[50.,50.]])
    for panel in ('internal','development'):np.savez_compressed(fixture/f'inputs/{panel}_observed.npz',precursor=prec,neutral=neutral,adduct=np.zeros((3,2),int))
    actual_here=retrieval.HERE;actual_ppms=retrieval.PPMS
    retrieval.HERE=fixture;retrieval.PPMS=(20,)
    # Suppress updating the real status; fixture remains separate.
    retrieval.state=lambda *args,**kw:None
    retrieval.score()
    checks=0
    for panel in ('internal','development'):
        for cat in CATALOGS:
            for arm in ARMS:
                b=np.load(fixture/f'ranking/{panel}_{cat}_20_{arm}.npz')
                assert np.diff(b['offsets']).tolist()==[2,1,0]
                for q in range(3):
                    lo,hi=b['offsets'][q:q+2];ids=b['ids'][lo:hi];scores=b['scores'][lo:hi]
                    if q==2:
                        assert len(ids)==0 and np.all(analyze.evaluate(scores,ids,-1)[0]==0)
                    else:
                        v,rank=analyze.evaluate(scores,ids,int(ids[0]));assert rank==1 and v[0]>0 and v[1]>0
                    checks+=1
    v,rank=analyze.evaluate(np.array([3.,2.,2.,1.]),np.array([1,2,3,4]),3)
    assert np.allclose(v[:6],[5/12,0,1,1,1,1]) and rank==3
    v,rank=analyze.evaluate(np.array([2.,2.,1.]),np.array([1,2,3]),2)
    assert np.allclose(v[:3],[.75,.5,1]) and rank==2
    x=rng.normal(size=(200,3));y=(x[:,0]+x[:,1]>0).astype(int)
    result,prob=analyze.calibration(x,y,x[:20],y[:20],np.r_[0,np.ones(19,int)])
    assert prob[0]==0 and np.isfinite(prob).all() and sum(b['n'] for b in result['bins'])==20
    retrieval.HERE=actual_here;retrieval.PPMS=actual_ppms
    save(HERE/'checks/pipeline_fixture.json',dict(status='PASS',utc=utc(),rankings_checked=checks,
        checks=['multi-representation max','COCONUT membership','empty retrieval','singleton confidence','tie-aware metrics','calibration empty-pool rule'],
        real_query_answers_read=False,scientific_evaluation=False))
    log('PIPELINE_FIXTURE_PASS',checks=checks)

if __name__=='__main__':main()
