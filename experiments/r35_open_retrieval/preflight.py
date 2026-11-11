"""Technical checks and timing only; no development answer access."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from r35_common import *
import importlib.util
import numpy as np,pyarrow.parquet as pq
from catalogue import parse_structure,encode,sources,check_public_train_cache
from retrieval import SHIFTS,window,ranked_groups,prepare_queries
from threadpoolctl import threadpool_info

def main():
    start=time.monotonic();disk();state('TECHNICAL_PREFLIGHT',active_process=True,pid=os.getpid())
    review=read(R34/'COMPLETED_REVIEW.json');assert review['status']=='COMPLETE_AUDITED_POSITIVE_DEVELOPMENT'
    checkpoint_audit=read(R34/'checks/completed_checkpoint_replay.json')
    assert [checkpoint_audit['arms'][a]['best_epoch'] for a in ARMS[:3]]==[8,8,7]
    verified=[]
    for panel in ('internal','development'):
        for arm in ARMS[:3]:
            path=prediction_path(panel,arm);m=read(prediction_manifest(panel,arm))
            expected=m['files'][path.relative_to(R34).as_posix()]
            assert sha(path)==expected
            x=np.load(path,mmap_mode='r');assert x.shape==(4096,4096) and np.isfinite(x).all()
            verified.append(dict(panel=panel,arm=arm,sha256=expected))
    # Independent public implementation: different representation of charge/multiplier.
    chem_path=ROOT/'research/b416/external/ahmedberatozer__casmi26-v3-models/code/casmi/chem.py'
    spec=importlib.util.spec_from_file_location('public_chem_r35',chem_path);chem=importlib.util.module_from_spec(spec);spec.loader.exec_module(chem)
    ads=list(SHIFTS);neutral=np.linspace(100,700,len(ads));prec=neutral+np.array([SHIFTS[a] for a in ads])
    public=chem.neutral_mass(prec,np.array(ads));mass_error=float(np.max(abs(public-neutral)))
    assert mass_error<1e-5,(mass_error,public-neutral)
    rng=np.random.default_rng(SEED)
    # Sparse binary search vs independent exhaustive admission, including boundaries.
    masses=np.sort(np.r_[rng.uniform(45,1500,5000),300*(1+np.array([-31,-30,-20,-10,0,10,20,30,31])*1e-6)])
    index=np.arange(len(masses))
    for ppm in PPMS:
        obs=np.array([300.,700.]);nm=np.array([300.,700.-SHIFTS['[M+H]+']])
        fast=window(masses,index,nm,obs,ppm)
        exact=np.flatnonzero(np.any((masses[:,None]>=nm-obs*ppm*1e-6)&(masses[:,None]<=nm+obs*ppm*1e-6),axis=1))
        assert np.array_equal(fast,exact)
    # Group maximum and tie order independent of source-row ordering; empty pool allowed.
    values=np.array([3.,1.,4.,4.,2.]);groups=np.array([2,2,3,1,1]);ids,ss=ranked_groups(values,groups)
    assert ids.tolist()==[1,3,2] and ss.tolist()==[4.,4.,3.]
    for _ in range(10):
        perm=rng.permutation(len(values));ii,vv=ranked_groups(values[perm],groups[perm]);assert np.array_equal(ii,ids) and np.array_equal(vv,ss)
    assert len(ranked_groups(np.empty(0),np.empty(0,np.int64))[0])==0
    # Binary score must equal explicit sum over on-bits, including bits511/512.
    bits=rng.integers(2,size=(33,4096),dtype=np.uint8);z=rng.normal(size=(4096,3))
    decoded=np.unpackbits(np.packbits(bits,axis=1),axis=1);assert np.array_equal(bits,decoded)
    mat=decoded.astype(float)@z
    scalar=np.array([z[np.flatnonzero(b)].sum(0) for b in bits])
    assert np.allclose(mat,scalar,atol=1e-9,rtol=1e-12)
    train,coco=sources();bench={}
    for name,frame,n in [('train',train,512),('coconut',coco,512)]:
        pick=rng.choice(len(frame),n,replace=False);t=time.monotonic();valid=0
        for i in pick:
            row=frame.iloc[i];m,why=parse_structure(str(row['normalized_smiles' if name=='train' else 'canonical_smiles']))
            if why:continue
            result=encode(m,str(row['metric_key']) if name=='train' else None);assert result is not None;valid+=1
        elapsed=time.monotonic()-t
        bench[name]=dict(sample=n,valid=valid,seconds=elapsed,projected_full_seconds=elapsed/n*len(frame))
    queries=prepare_queries()
    # Original precision and saved GPU-input array agree within the known float32 representation.
    conditions=np.load(R32/'data/conditions.npy',mmap_mode='r')
    for panel in ('internal','development'):
        pairs=np.load(R34/f'inputs/{panel}_pairs.npy');observed=np.load(HERE/f'inputs/{panel}_observed.npz')
        assert np.max(abs(observed['precursor']-np.asarray(conditions[pairs,0],float)*1500))<0.001
    cache=check_public_train_cache()
    threads=threadpool_info();assert all(x['num_threads']==1 for x in threads),threads
    result=dict(status='TECHNICAL_PASS',utc=utc(),seconds=time.monotonic()-start,catalogue_benchmark=bench,
        projected_catalogue_seconds=sum(x['projected_full_seconds'] for x in bench.values()),
        independent_adduct_max_error_da=mass_error,public_adduct_code_sha256=sha(chem_path),
        prediction_sources=verified,query_sources=queries,public_cache=cache,
        threadpools=threads,labels_read=False,training_or_scientific_scores=False,synthetic_and_timing_only=True)
    save(HERE/'checks/preflight.json',result);state('TECHNICAL_PREFLIGHT_PASSED',active_process=False)
    log('TECHNICAL_PASS',projected_catalogue_hours=result['projected_catalogue_seconds']/3600,seconds=result['seconds'])

if __name__=='__main__':main()
