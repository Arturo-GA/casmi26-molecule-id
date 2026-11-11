import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
from evaluate import metric,interval,formula
import numpy as np,pandas as pd,pyarrow as pa
pa.set_cpu_count(1);pa.set_io_thread_count(1)
sys.path.append(str(R35))
from retrieval import SHIFTS,window

def main():
 start=time.monotonic();assert not(HERE/'POST_DIAGNOSTIC.json').exists();done=read(HERE/'TRAINING_COMPLETE.json')
 for f,h in done['files'].items():assert sha(HERE/f)==h,f
 files=[Path(__file__),HERE/'POST_DIAGNOSTIC_PROTOCOL.txt',HERE/'RESULTS.json',HERE/'per_query.csv',HERE/'TRAINING_COMPLETE.json']
 save(HERE/'POST_DIAGNOSTIC_FREEZE.json',dict(utc=utc(),retrospective=True,files={str(p.relative_to(ROOT)):sha(p) for p in files}))
 cat=pd.read_parquet(R35/'catalogue/representations.parquet');fp=np.load(R35/'catalogue/fingerprints.npy',mmap_mode='r')
 keys,grp=np.unique(cat.key.to_numpy(),return_inverse=True);mass=cat.mass.to_numpy(float);order=np.argsort(mass,kind='stable');masses=mass[order]
 meta=pd.read_parquet(R32/'data/training_identities.parquet');obs=pd.read_parquet(R32/'data/packed_metadata.parquet',columns=['precursor_mz','adduct'])
 pairs=np.load(HERE/'inputs/internal_pairs.npy');ids=np.load(HERE/'inputs/internal_ids.npy')
 pre=obs.precursor_mz.to_numpy()[pairs];shifts=np.array([SHIFTS[a] for a in read(R32/'target_contract.json')['adducts']]);neutral=pre-shifts[obs.adduct.to_numpy()[pairs]]
 base=np.load(HERE/'predictions/0000_frozen_internal.npy').astype(float);fit=np.load(HERE/'predictions/0000_frozen_fit_check.npy').astype(float)
 zs={'frozen':base};control_details={}
 valid=np.load(HERE/'inputs/swap_valid.npy');base_swap=np.load(HERE/'predictions/0000_frozen_swap.npy').astype(float)
 for a in ('mass','mixture'):
  zs[a]=np.load(HERE/f'predictions/2400_{a}_internal.npy').astype(float)
  d=np.load(HERE/f'predictions/2400_{a}_fit_check.npy').astype(float)-fit;mu=d.mean(0)
  zs[a+'_global_vector']=base+mu;zs[a+'_global_scalar']=base+mu.mean()
  donor=np.load(HERE/f'predictions/2400_{a}_swap.npy').astype(float)-base_swap
  z=np.full(base.shape,np.nan);z[valid]=base[valid]+donor;zs[a+'_donor_delta']=z
  control_details[a]=dict(mean_scalar=float(mu.mean()),vector_norm=float(np.linalg.norm(mu)),fit_n=128)
 pools=[window(masses,order,neutral[i],pre[i],20) for i in range(len(ids))]
 unique=np.unique(np.concatenate(pools));forms={int(i):formula(cat.iloc[int(i)].smiles) for i in unique}
 log('DIAGNOSTIC_FORMULAS_READY',representations=len(unique))
 previous=pd.read_csv(HERE/'per_query.csv');rows=[]
 for q,(identity,ix) in enumerate(zip(ids,pools)):
  t=str(meta.iloc[int(identity)].key);tf=str(meta.iloc[int(identity)].formula)
  gid,inv=np.unique(grp[ix],return_inverse=True);kk=keys[gid];hit=np.flatnonzero(kk==t);assert len(hit)==1;true=int(hit[0])
  same=np.array([forms[int(i)]==tf for i in ix]);same_gid,same_inv=np.unique(grp[ix[same]],return_inverse=True);same_keys=keys[same_gid]
  h=np.flatnonzero(same_keys==t);st=int(h[0]) if len(h) else None
  names=[a for a in zs if np.isfinite(zs[a][q]).all()]
  z=np.column_stack([zs[a][q] for a in names]);scores=np.unpackbits(np.asarray(fp[ix]),axis=1).astype(float)@z
  for col,a in enumerate(names):
   values=np.full(len(gid),-np.inf);np.maximum.at(values,inv,scores[:,col]);m=metric(values,true)
   restricted=np.full(len(same_gid),-np.inf);np.maximum.at(restricted,same_inv,scores[same,col]);f=metric(restricted,st)
   row=dict(index=q,key=t,scaffold=str(meta.iloc[int(identity)].scaffold_group),arm=a,n_same_formula=len(same_gid),true_in_formula_pool=st is not None)
   for n,v in zip(('mrr25','top1','recall25'),m):row[n]=float(v)
   for n,v in zip(('formula_mrr25','formula_top1','formula_recall25'),f):row[n]=float(v)
   rows.append(row)
   if a in ('frozen','mass','mixture'):
    old=previous[(previous.panel=='internal')&(previous.arm==a)&(previous.step==(0 if a=='frozen' else 2400))&(previous['index']==q)]
    assert len(old)==1 and np.allclose(m,old[['mrr25','top1','recall25']].to_numpy()[0],atol=1e-12,rtol=0)
 df=pd.DataFrame(rows);df.to_csv(HERE/'post_diagnostic_per_query.csv',index=False)
 summaries={a:dict(n=len(g),**{m:float(g[m].mean()) for m in ['mrr25','top1','recall25','formula_mrr25','formula_top1','formula_recall25']}) for a,g in df.groupby('arm')}
 comparisons={}
 for a in ('mass','mixture'):
  for b in ('frozen',a+'_global_vector',a+'_global_scalar',a+'_donor_delta'):
   aa=df[df.arm==a].set_index('index');bb=df[df.arm==b].set_index('index');joint=aa.index.intersection(bb.index)
   aa=aa.loc[joint];bb=bb.loc[joint]
   for metric_name in ('mrr25','formula_mrr25'):
    d=aa[metric_name].to_numpy()-bb[metric_name].to_numpy()
    comparisons[f'{a}-{b}/{metric_name}']=dict(n=len(joint),delta=float(d.mean()),ci95=interval(d,aa.scaffold),improved=int((d>0).sum()),harmed=int((d<0).sum()))
 result=dict(status='COMPLETE_RETROSPECTIVE_SIGNAL_ATTRIBUTION',utc=utc(),seconds=time.monotonic()-start,
  primary_result_replayed=1536,unique_structures_formula_checked=len(unique),summary=summaries,contrasts=comparisons,global_controls=control_details,
  formula_truth_absent=int((~df[df.arm=='frozen'].true_in_formula_pool).sum()),
  formula_is_oracle_diagnostic_only=True,individual_donor_control_n=29,trained=False,sealed_read=False,submission=False,
  no_mixture_superiority_claim=True,original_result_preserved=True)
 save(HERE/'POST_DIAGNOSTIC.json',result);log('POST_DIAGNOSTIC_COMPLETE',summary=summaries,contrasts=comparisons)
if __name__=='__main__':main()
