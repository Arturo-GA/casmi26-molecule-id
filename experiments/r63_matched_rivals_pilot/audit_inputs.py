"""Validate negative identities/mass windows and replay archived R35 ranking."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
import numpy as np,pandas as pd,pyarrow as pa
pa.set_cpu_count(1);pa.set_io_thread_count(1)
from evaluate import metric
sys.path.append(str(R35))
from retrieval import SHIFTS,window

def main():
 start=time.monotonic();assert not(HERE/'INPUT_AUDIT.json').exists();p=read(HERE/'PREPARED.json')
 for f,h in p['source_pins'].items():assert sha(ROOT/f)==h,f
 for f,h in p['input_pins'].items():assert sha(HERE/'inputs'/f)==h,f
 pairs=np.load(HERE/'inputs/train_pairs.npy');mol=np.load(R32/'data/molecule.npy',mmap_mode='r');q=mol[pairs[:,0]]
 assert np.array_equal(q,mol[pairs[:,1]]) and len(np.unique(q))==len(q)
 roles=np.load(R34/'inputs/identity_role.npy');assert (roles[q]==0).all()
 meta=pd.read_parquet(R32/'data/training_identities.parquet');groups=meta.identity_group.to_numpy();keys=meta.key.to_numpy()
 fp=np.load(R32/'data/fingerprints_train.npy',mmap_mode='r')
 obs=pd.read_parquet(R32/'data/packed_metadata.parquet',columns=['precursor_mz','adduct']);pre=obs.precursor_mz.to_numpy()[pairs]
 shifts=np.array([SHIFTS[a] for a in read(R32/'target_contract.json')['adducts']]);neutral=pre-shifts[obs.adduct.to_numpy()[pairs]]
 sizes=[];audited=0
 for arm in ('mass','mixture'):
  cand=np.load(HERE/f'inputs/{arm}_candidates.npy');pos=np.load(HERE/f'inputs/{arm}_positive.npy');valid=cand>=0
  assert np.array_equal(cand[np.arange(len(q)),pos],q);assert (roles[cand[valid]]==0).all()
  sizes.append(valid.sum(1))
  for i in range(len(q)):
   a=cand[i,valid[i]];neg=np.delete(a,pos[i]);assert len(set(groups[a]))==len(a) and len(set(keys[a]))==len(a)
   assert not np.any(np.all(fp[neg]==fp[q[i]],axis=1));assert not np.any(groups[neg]==groups[q[i]])
   error=np.min(np.abs(meta.mass.to_numpy()[neg,None]-neutral[i][None,:])/pre[i][None,:]*1e6,axis=1)
   assert (error<=20.0000001).all();audited+=len(neg)
 assert np.array_equal(*sizes)
 # Exact candidate ID/score replay against R35's historical, frozen lists on
 # eight fixed pilot queries, rather than a test mirroring this implementation.
 cat=pd.read_parquet(R35/'catalogue/representations.parquet');fpc=np.load(R35/'catalogue/fingerprints.npy',mmap_mode='r')
 ck,g=np.unique(cat.key.to_numpy(),return_inverse=True);m=cat.mass.to_numpy();order=np.argsort(m,kind='stable');mm=m[order]
 positions=np.load(HERE/'inputs/internal_positions.npy')[:8];observed=np.load(R35/'inputs/internal_observed.npz');zs=np.load(R34/'evaluation/internal/epoch08_pretrained_logits.npy',mmap_mode='r')
 previous=np.load(R35/'ranking/internal_union_20_pretrained.npz');previouskeys=read(R35/'ranking/identity_keys.json')
 assert list(ck)==previouskeys
 errors=[]
 for index in positions:
  ix=window(mm,order,observed['neutral'][index],observed['precursor'][index],20)
  ids,inv=np.unique(g[ix],return_inverse=True);scores=np.unpackbits(np.asarray(fpc[ix]),axis=1).astype(float)@np.asarray(zs[index],float)
  val=np.full(len(ids),-np.inf);np.maximum.at(val,inv,scores)
  lo,hi=previous['offsets'][index:index+2];oldids=previous['ids'][lo:hi];oldscores=previous['scores'][lo:hi];sort=np.argsort(oldids)
  assert np.array_equal(ids,oldids[sort]);errors.append(float(np.max(np.abs(val-oldscores[sort]))))
 assert max(errors)<1e-8
 # Execute real metadata/chemical representation path for the evaluator.
 from evaluate import formula
 assert all(isinstance(formula(s),str) for s in cat.iloc[ix[:8]].smiles)
 assert np.allclose(metric(np.array([1.,1.]),0),[.75,.5,1])
 result=dict(status='PASS_COMPLETE_NEGATIVE_AND_ARCHIVED_RETRIEVAL_AUDIT',utc=utc(),seconds=time.monotonic()-start,
  unique_training_queries=len(q),negative_presentations_audited=audited,paired_effective_candidate_counts_equal=True,
  fit_roles_only=True,no_alias_rivals=True,no_fingerprint_identical_rivals=True,all_negative_precursor_windows_valid=True,
  archived_R35_queries_replayed=8,max_score_error=max(errors),tie_epsilon=1e-6,evaluation_script_sha256=sha(HERE/'evaluate.py'),
  no_training_or_reserved_labels=True,prepared_sha256=sha(HERE/'PREPARED.json'))
 save(HERE/'INPUT_AUDIT.json',result);log('INPUT_AUDIT_PASS',**result)
if __name__=='__main__':main()
