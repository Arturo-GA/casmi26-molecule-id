import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
import numpy as np,pandas as pd,pyarrow as pa
pa.set_cpu_count(1);pa.set_io_thread_count(1)
sys.path.append(str(R35))
from retrieval import SHIFTS,window

def hash_order(ids,keys,salt):
 return np.array(sorted(ids,key=lambda i:hashlib.sha256((salt+str(keys[i])).encode()).hexdigest()),np.int64)

def main():
 start=time.monotonic();assert not(HERE/'PREPARED.json').exists();disk()
 state('PREPARING_INPUTS',active_process=True,pid=os.getpid(),training_started=False)
 out=HERE/'inputs';out.mkdir(exist_ok=True)
 meta=pd.read_parquet(R32/'data/training_identities.parquet')
 role=np.load(R34/'inputs/identity_role.npy');fit=np.flatnonzero(role==0);internal=np.flatnonzero(role==1)
 assert len(fit)==106531 and len(internal)==4096
 for a,b in [(fit,np.flatnonzero(role>0))]:
  for col in ('key','identity_group','scaffold_group'):assert not set(meta.iloc[a][col])&set(meta.iloc[b][col]),col
 mass=meta.mass.to_numpy(float);formula=meta.formula.to_numpy();group=meta.identity_group.to_numpy();keys=meta.key.to_numpy()
 fp=np.load(R32/'data/fingerprints_train.npy',mmap_mode='r');pop=np.array([i.bit_count() for i in range(256)],np.uint8);ones=pop[fp].sum(1)
 # Keep one representation per identity group as a negative, while every query
 # excludes its entire group, not just its chosen representative.
 negfit=meta.iloc[fit].sort_values('key').drop_duplicates('identity_group').index.to_numpy()
 order=negfit[np.argsort(mass[negfit],kind='stable')];masses=mass[order]
 obs=pd.read_parquet(R32/'data/packed_metadata.parquet',columns=['precursor_mz','adduct','instrument','ce_mean','ce_min','ce_max','ce_known','ce_count'])
 contract=read(R32/'target_contract.json');shift=np.array([SHIFTS[a] for a in contract['adducts']])
 mol=np.load(R32/'data/molecule.npy',mmap_mode='r');lengths=np.diff(np.load(R32/'data/offsets.npy',mmap_mode='r'))
 original=np.load(R34/'inputs/train_pairs.npy',mmap_mode='r')[0]
 rng=np.random.default_rng(63063);sequence=rng.permutation(len(original));K=16;steps=2400
 pairs=[];candidates={'mass':[],'mixture':[]};positives={'mass':[],'mixture':[]};bounds=[0]
 batchsize=blocks=0;different=0;seen=0;empty=0;alias_removed=0;collision_removed=0;poolcounts=[];samecounts=[];difficult=[]
 for pos in sequence:
  pair=np.array(original[pos]);q=int(mol[pair[0]]);assert role[q]==0 and mol[pair[1]]==q
  seen+=1;pre=obs.precursor_mz.to_numpy()[pair];ad=obs.adduct.to_numpy()[pair]
  pool=window(masses,order,pre-shift[ad],pre,20)
  alias=group[pool]==group[q];alias_removed+=int(alias.sum());pool=pool[~alias]
  equal=np.all(fp[pool]==fp[q],axis=1);collision_removed+=int(equal.sum());pool=pool[~equal]
  if not len(pool):empty+=1;continue
  # Preserve R34's singleton exception: long pairs run alone, never truncate.
  need=int(((lengths[pair]+127)//128).sum())
  if batchsize and (batchsize==16 or blocks+need>128):
   bounds.append(len(pairs));batchsize=blocks=0
   if len(bounds)-1==steps:break
  n=min(K,len(pool));a=rng.choice(pool,n,replace=False)
  same=pool[formula[pool]==formula[q]]
  if len(same):
   inter=pop[fp[same]&fp[q]].sum(1);tan=inter/np.maximum(ones[same]+ones[q]-inter,1)
   hard=same[np.lexsort((same,-tan))[:min((n+1)//2,len(same))]];difficult.append(float(tan.max()))
  else:hard=np.array([],np.int64);difficult.append(0.)
  rest=pool[~np.isin(pool,hard)];b=np.r_[hard,rng.choice(rest,n-len(hard),replace=False)]
  assert len(a)==len(b)==n and len(set(b))==n and (role[b]==0).all()
  different+=int(set(a)!=set(b));poolcounts.append(len(pool));samecounts.append(len(same))
  for arm,neg in [('mass',a),('mixture',b)]:
   cand=np.r_[q,neg];perm=rng.permutation(len(cand));row=np.full(K+1,-1,np.int32);row[:len(cand)]=cand[perm]
   candidates[arm].append(row);positives[arm].append(int(np.flatnonzero(perm==0)[0]))
  pairs.append(pair);batchsize+=1;blocks+=need
 assert len(bounds)-1==steps and len(pairs)==bounds[-1]
 pp=np.array(pairs,np.int64);np.save(out/'train_pairs.npy',pp);np.save(out/'train_bounds.npy',np.array(bounds,np.int64))
 for arm in candidates:
  np.save(out/f'{arm}_candidates.npy',np.array(candidates[arm],np.int32));np.save(out/f'{arm}_positive.npy',np.array(positives[arm],np.int64))
 intids=np.load(R34/'inputs/internal_ids.npy');intpairs=np.load(R34/'inputs/internal_pairs.npy')
 selected=hash_order(np.arange(len(intids)),keys[intids],'R63-internal-')[:512]
 ids=intids[selected];pairs_eval=intpairs[selected]
 np.save(out/'internal_positions.npy',selected);np.save(out/'internal_ids.npy',ids);np.save(out/'internal_pairs.npy',pairs_eval)
 trainids=mol[pp[:,0]];chosen=hash_order(np.arange(len(trainids)),keys[trainids],'R63-fit-')[:128]
 np.save(out/'fit_check_ids.npy',trainids[chosen]);np.save(out/'fit_check_pairs.npy',pp[chosen])
 # Compatible controls: same formula and identical unordered acquisition
 # condition tuples for both real measurements, different identity group.
 columns=['adduct','instrument','ce_mean','ce_min','ce_max','ce_known','ce_count']
 cond=obs[columns].fillna(-999).to_numpy()
 def signature(i):return (str(formula[intids[i]]),tuple(sorted(tuple(float(v) for v in row) for row in cond[intpairs[i]])))
 groups={}
 for i in range(len(intids)):groups.setdefault(signature(i),[]).append(i)
 donors=[]
 for pos in selected:
  pool=[i for i in groups[signature(pos)] if group[intids[i]]!=group[intids[pos]]]
  donors.append(int(hash_order(pool,keys[intids],'R63-donor-')[0]) if pool else -1)
 donors=np.array(donors,np.int64);valid=donors>=0
 np.save(out/'swap_valid.npy',valid);np.save(out/'swap_donor_ids.npy',intids[donors[valid]]);np.save(out/'swap_pairs.npy',intpairs[donors[valid]])
 cfg=read(R34/'config.json');cfg.update(seed=63063,arms=['mass','mixture'],total_steps=steps,ranking_negatives=K,check_steps=[0,1200,2400],selection='fixed_step2400_no_checkpoint_search')
 cfg['optimizer']['lr']=.00002;save(HERE/'config.json',cfg)
 paths=[HERE/'PROTOCOL.txt',HERE/'config.json',Path(__file__),HERE/'common.py',R34/'models/pretrained_best_internal.pt',R34/'inputs/target_statistics.json',R34/'inputs/identity_role.npy',R34/'inputs/train_pairs.npy',R34/'inputs/internal_ids.npy',R34/'inputs/internal_pairs.npy',R34/'evaluation/internal/epoch08_pretrained_logits.npy',R32/'target_contract.json',R32/'foundation_model.py',R32/'training_io.py',R34/'runtime.py',R34/'r34_common.py',R35/'retrieval.py',R35/'r35_common.py',R35/'catalogue/manifest.json',R35/'catalogue/representations.parquet',R35/'catalogue/fingerprints.npy']
 paths += [R32/'data'/n for n in ['training_identities.parquet','packed_metadata.parquet','spectra.npy','offsets.npy','conditions.npy','adduct.npy','instrument.npy','molecule.npy','role.npy','fingerprints_train.npy','properties_train.npy','fit_statistics.json']]
 pins={str(p.relative_to(ROOT)):sha(p) for p in paths}
 result=dict(status='INPUTS_PREPARED_NOT_TRAINED',utc=utc(),seconds=time.monotonic()-start,steps=steps,queries=len(pp),views=len(pp)*2,
  queries_inspected=seen,queries_without_distinct_fit_rival=empty,negative_alias_rows_excluded=alias_removed,negative_fp_collision_rows_excluded=collision_removed,
  different_candidate_sets=different,fraction_different=different/len(pp),pool_quantiles=np.quantile(poolcounts,[0,.25,.5,.75,1]).tolist(),same_formula_pool_quantiles=np.quantile(samecounts,[0,.25,.5,.75,1]).tolist(),
  nearest_sameformula_tanimoto_quantiles=np.quantile(difficult,[0,.5,.9,1]).tolist(),internal_n=512,compatible_swaps=int(valid.sum()),fit_check_n=128,
  comparison_gate=bool(different/len(pp)>=.2),source_pins=pins,input_pins={p.name:sha(p) for p in out.iterdir()},no_sealed_read=True,
  exposure='internal: R33 pretraining and R34 checkpoint selection, no R34/R63 structural gradient or negative; observed development, not confirmation')
 save(HERE/'PREPARED.json',result);state('INPUTS_PREPARED' if result['comparison_gate'] else 'INSUFFICIENT_CONTRAST_STOP',active_process=False,training_started=False)
 log('PREPARED',**{k:v for k,v in result.items() if k not in ('source_pins','input_pins')})
if __name__=='__main__':main()
