"""Reuse R44/R45 spectral encodings; build selector inputs without new inference."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
import numpy as np
def main():
    assert not (HERE/'VALIDATION_CACHE_COMPLETE.json').exists();start=time.monotonic();report={}
    c=np.load(R32/'data/conditions.npy',mmap_mode='r');ad=np.load(R32/'data/adduct.npy',mmap_mode='r');ins=np.load(R32/'data/instrument.npy',mmap_mode='r')
    for panel,source in [('A',R44),('B',R45)]:
        v=loadz(source/'inputs/views.npz');rows=v['rows'];logits=np.load(source/'predictions/spectral_logits.npy',mmap_mode='r');reps=np.load(source/'predictions/features.npy',mmap_mode='r')
        path=HERE/f'cache/{panel}_features.npy';a=np.lib.format.open_memmap(path,mode='w+',dtype=np.float32,shape=(len(rows),346))
        for lo in range(0,len(rows),512):
            hi=min(lo+512,len(rows));z=np.asarray(logits[lo:hi],np.float32);p=1/(1+np.exp(-np.clip(z,-60,60)))
            entropy=(p*np.logaddexp(0,-z)+(1-p)*np.logaddexp(0,z)).mean(1)
            quality=np.column_stack([entropy,p.sum(1)/128,abs(z).mean(1)/10,(z>0).mean(1)])
            condition=np.column_stack([c[rows[lo:hi]],np.eye(11,dtype=np.float32)[ad[rows[lo:hi]]],np.eye(5,dtype=np.float32)[ins[rows[lo:hi]]]])
            a[lo:hi]=np.column_stack([reps[lo:hi],condition,quality]);assert np.isfinite(a[lo:hi]).all()
        a.flush();del a
        report[panel]=dict(features=path.relative_to(ROOT).as_posix(),sha256=sha(path),spectra=len(rows),queries=len(v['query_indices']),
          logits=(source/'predictions/spectral_logits.npy').relative_to(ROOT).as_posix(),logits_sha256=sha(source/'predictions/spectral_logits.npy'),
          views=(source/'inputs/views.npz').relative_to(ROOT).as_posix(),views_sha256=sha(source/'inputs/views.npz'),encoder_repeated=False)
    result=dict(status='READY_FOR_TRAINING_IMPLEMENTATION',utc=utc(),panels=report,seconds=time.monotonic()-start,new_gpu_inference=False,
      feature_contract=dict(dimension=346,spectral=[0,320],metadata=[320,342],quality=[342,346]),labels_read=False)
    save(HERE/'VALIDATION_CACHE_COMPLETE.json',result);state('CACHE_READY_FOR_TRAINING',active_process=False,pid=None);log('VALIDATION_CACHE_COMPLETE',**result)
if __name__=='__main__':main()
