import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from r51_common import *
import pandas as pd,pyarrow as pa
pa.set_cpu_count(1);pa.set_io_thread_count(1)

def main():
    assert not (HERE/'TRAINING_CACHE_READY.json').exists();start=time.monotonic();reports={}
    for p,h in read(HERE/'PUBLIC_CACHE_READY.json')['files'].items():assert sha(HERE/p)==h
    for panel in ('fit','A','B'):
        layout=loadz(HERE/f'inputs/{panel}_layout.npz');features=np.load(HERE/f'inputs/{panel}_features.npy');public=np.load(HERE/f'cache/{panel}_public_scores.npy');c=pd.read_parquet(HERE/f'inputs/{panel}_candidates.parquet');roster=pd.read_parquet(HERE/f'inputs/{panel}_roster.parquet');N=len(roster);x=np.zeros((N,6,346),np.float32);mask=np.zeros((N,6),bool)
        if panel=='fit':
            old=loadz(HERE/'inputs/fit_own_scores.npz');pub=np.zeros((N,6,9),np.float32);own=np.zeros_like(pub);valid_candidates=np.zeros((N,9),bool)
        truth=[];group_index=[];counts=[]
        for q,row in enumerate(roster.itertuples(index=False)):
            vl,vh=layout['view_offsets'][q:q+2];cl,ch=layout['candidate_offsets'][q:q+2];x[q,:vh-vl]=features[vl:vh];mask[q,:vh-vl]=True
            if panel=='fit':
                assert c.key.iloc[cl]==row.key and row.key not in set(c.key.iloc[cl+1:ch]);assert 2<=ch-cl<=9
                pub[q,:vh-vl,:ch-cl]=public[cl:ch,:vh-vl].T;ol,oh=old['offsets'][q:q+2];own[q,:vh-vl,:ch-cl]=old['raw'][ol:oh].reshape(vh-vl,ch-cl);valid_candidates[q,:ch-cl]=True
            else:
                keys,inv=np.unique(c.key.iloc[cl:ch].to_numpy(dtype=str),return_inverse=True);hit=np.flatnonzero(keys==row.key);truth.append(int(hit[0]) if len(hit) else -1);group_index.extend(inv.tolist());counts.append(len(keys))
        np.savez_compressed(HERE/f'cache/{panel}_features.npz',features=x,valid=mask)
        if panel=='fit':np.savez_compressed(HERE/'cache/fit_targets.npz',public=pub,own=own,valid_candidates=valid_candidates)
        else:np.savez_compressed(HERE/f'cache/{panel}_evaluation.npz',offsets=layout['candidate_offsets'],group_index=np.array(group_index,np.int32),group_count=np.array(counts),truth=np.array(truth),groups=roster.scaffold_group.to_numpy(dtype=str))
        reports[panel]=dict(queries=N,spectra=int(mask.sum()),candidates=len(c),feature_shape=list(x.shape))
    paths=list((HERE/'cache').glob('*.np*'))
    for p in paths:
        if p.suffix=='.npz':
            for k,v in loadz(p).items():assert not v.dtype.hasobject,(p,k)
    result=dict(utc=utc(),status='TRAINING_CACHE_READY',panels=reports,files={p.relative_to(HERE).as_posix():sha(p) for p in paths},seconds=time.monotonic()-start,all_arrays_without_pickle=True,sealed_read=False)
    save(HERE/'TRAINING_CACHE_READY.json',result);state('READY_FOR_TRAINING_PREFLIGHT',active_process=False,pid=None);log('TRAINING_CACHE_READY',**result)

if __name__=='__main__':main()
