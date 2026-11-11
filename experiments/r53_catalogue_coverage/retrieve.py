"""Observed mass windows only. No access to reference answers or their formulae."""
import os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
import numpy as np

def retrieve(table, spectra, directory, n_queries):
    mass=table.mass.to_numpy(dtype=np.float64)
    order=np.argsort(mass,kind='stable'); sorted_mass=mass[order]
    assert np.isfinite(mass).all()
    directory.mkdir(parents=True,exist_ok=True)
    result={}
    for ppm in (10,20,30):
        ids=[]; offsets=[0]
        for q in range(n_queries):
            take=np.flatnonzero(spectra['query']==q)
            assert len(take)>0
            chunks=[]
            for nm,pre in zip(spectra['neutral'][take],spectra['precursor'][take]):
                assert np.isfinite(nm) and np.isfinite(pre) and pre>0
                delta=pre*ppm*1e-6
                lo=np.searchsorted(sorted_mass,nm-delta,'left')
                hi=np.searchsorted(sorted_mass,nm+delta,'right')
                chunks.append(order[lo:hi])
            chosen=np.unique(np.concatenate(chunks)).astype(np.int32)
            ids.extend(chosen.tolist()); offsets.append(len(ids))
        p=directory/f'windows_{ppm}.npz'
        np.savez_compressed(p,indices=np.asarray(ids,dtype=np.int32),offsets=np.asarray(offsets,dtype=np.int64))
        result[ppm]=p
    return result
