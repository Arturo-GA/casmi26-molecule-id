"""CPU1 audit of frozen predictions on open observed-mass candidate windows."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
import numpy as np,pandas as pd,pyarrow as pa
pa.set_cpu_count(1);pa.set_io_thread_count(1)
from functools import lru_cache
import importlib.util
sys.path.append(str(R35))
from retrieval import SHIFTS,window
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

def metric(scores,true):
 if true is None:return np.zeros(3)
 n=int(np.sum(scores>scores[true]+1e-6));ties=int(np.sum(np.abs(scores-scores[true])<=1e-6));assert ties>0
 return np.array([sum(1/r for r in range(n+1,min(n+ties,25)+1))/ties,1/ties if n==0 else 0,max(0,min(25-n,ties))/ties])

def interval(delta,groups):
 _,inv=np.unique(np.asarray(groups,str),return_inverse=True);n=inv.max()+1
 totals=np.bincount(inv,weights=np.asarray(delta,float));counts=np.bincount(inv)
 rng=np.random.default_rng(63064);draw=rng.integers(0,n,(2000,n));values=totals[draw].sum(1)/counts[draw].sum(1)
 return np.quantile(values,[.025,.975]).tolist()

@lru_cache(maxsize=6000)
def formula(smiles):return rdMolDescriptors.CalcMolFormula(Chem.MolFromSmiles(smiles))

def main():
 started=time.monotonic();assert not(HERE/'RESULTS.json').exists();done=read(HERE/'TRAINING_COMPLETE.json')
 assert done['status']=='TRAINED_PREDICTIONS_FROZEN_BEFORE_EVALUATION'
 for name,digest in done['files'].items():assert sha(HERE/name)==digest,name
 # Metric tie/absence/25-boundary controls are independent of learned values.
 assert np.allclose(metric(np.array([1.,1.]),0),[.75,.5,1])
 assert np.allclose(metric(np.arange(26),0),[0,0,0])
 assert np.allclose(metric(np.array([1.]),None),[0,0,0])
 assert np.allclose(metric(np.array([2.,1.]),1),[.5,0,1])
 cat=pd.read_parquet(R35/'catalogue/representations.parquet');fp=np.load(R35/'catalogue/fingerprints.npy',mmap_mode='r')
 keys,group=np.unique(cat.key.to_numpy(),return_inverse=True);mass=cat.mass.to_numpy(float);order=np.argsort(mass,kind='stable');masses=mass[order]
 meta=pd.read_parquet(R32/'data/training_identities.parquet');obs=pd.read_parquet(R32/'data/packed_metadata.parquet',columns=['precursor_mz','adduct'])
 shifts=np.array([SHIFTS[a] for a in read(R32/'target_contract.json')['adducts']])
 panels={}
 for name in ('internal','fit_check'):
  ids=np.load(HERE/f'inputs/{name}_ids.npy');pairs=np.load(HERE/f'inputs/{name}_pairs.npy')
  pre=obs.precursor_mz.to_numpy()[pairs];ad=obs.adduct.to_numpy()[pairs];neutral=pre-shifts[ad]
  panels[name]=dict(ids=ids,pairs=pairs,pre=pre,neutral=neutral)
 valid=np.load(HERE/'inputs/swap_valid.npy');idx=np.flatnonzero(valid)
 panels['swap']={k:v[idx] for k,v in panels['internal'].items()}
 donor=np.load(HERE/'inputs/swap_donor_ids.npy');assert len(donor)==29
 assert np.array_equal(meta.iloc[donor].formula.to_numpy(),meta.iloc[panels['swap']['ids']].formula.to_numpy())
 assert (meta.iloc[donor].identity_group.to_numpy()!=meta.iloc[panels['swap']['ids']].identity_group.to_numpy()).all()
 # Identity transform check on these already observed labels only.
 spec=importlib.util.spec_from_file_location('r63_metric',HERE.parent/'r61_full_base_contract/upload/metric_key.py')
 mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
 for i in np.r_[panels['internal']['ids'],panels['fit_check']['ids']]:assert mod.metric_key(meta.iloc[int(i)].smiles)==meta.iloc[int(i)].key
 paths=[(0,'frozen')]+[(s,a) for s in (1200,2400) for a in ('mass','mixture')]
 allrows=[];pool_stats={}
 for panel,query in panels.items():
  zs={(s,a):np.load(HERE/f'predictions/{s:04d}_{a}_{panel}.npy',mmap_mode='r') for s,a in paths}
  if panel=='internal':
   pos=np.load(HERE/'inputs/internal_positions.npy');expected=np.load(R34/'evaluation/internal/epoch08_pretrained_logits.npy',mmap_mode='r')[pos]
   replay=float(np.max(np.abs(zs[0,'frozen']-expected)));assert replay<2e-4,replay
  counts=[];missing=0
  for q,identity in enumerate(query['ids']):
   ix=window(masses,order,query['neutral'][q],query['pre'][q],20)
   gids,inv=np.unique(group[ix],return_inverse=True);kk=keys[gids];bits=np.unpackbits(np.asarray(fp[ix]),axis=1).astype(np.float64)
   t=str(meta.iloc[int(identity)].key);where=np.flatnonzero(kk==t);true=int(where[0]) if len(where) else None;missing+=int(true is None);counts.append(len(kk))
   z=np.column_stack([np.asarray(zs[s,a][q],float) for s,a in paths]);scores=bits@z
   for col,(step,arm) in enumerate(paths):
    values=np.full(len(gids),-np.inf);np.maximum.at(values,inv,scores[:,col]);m=metric(values,true)
    top=int(np.argmax(values)) if len(values) else None
    topsmiles=cat.iloc[int(ix[np.flatnonzero(inv==top)[np.argmax(scores[inv==top,col])]])].smiles if top is not None else None
    allrows.append(dict(panel=panel,index=q,key=t,scaffold=str(meta.iloc[int(identity)].scaffold_group),step=step,arm=arm,
      mrr25=float(m[0]),top1=float(m[1]),recall25=float(m[2]),candidate_count=len(kk),truth_present=true is not None,
      top_key=str(kk[top]) if top is not None else '',top_same_formula=bool(formula(topsmiles)==meta.iloc[int(identity)].formula) if topsmiles else False))
  pool_stats[panel]=dict(n=len(query['ids']),truth_absent=missing,candidate_count_quantiles=np.quantile(counts,[0,.5,1]).tolist())
  log('EVALUATED_PANEL',panel=panel,n=len(query['ids']))
 df=pd.DataFrame(allrows);df.to_csv(HERE/'per_query.csv',index=False)
 summary={}
 for (panel,step,arm),g in df.groupby(['panel','step','arm']):summary[f'{panel}/{step}/{arm}']={m:float(g[m].mean()) for m in ['mrr25','top1','recall25']}
 comparisons={}
 for panel in ('internal','fit_check'):
  base=df[(df.panel==panel)&(df.arm=='frozen')].sort_values('index')
  for arm in ('mass','mixture'):
   g=df[(df.panel==panel)&(df.arm==arm)&(df.step==2400)].sort_values('index');delta=g.mrr25.to_numpy()-base.mrr25.to_numpy()
   comparisons[f'{panel}/{arm}-frozen']=dict(delta_mrr25=float(delta.mean()),ci95_scaffold=interval(delta,base.scaffold),improved=int((delta>0).sum()),harmed=int((delta<0).sum()),delta_top1=float(g.top1.mean()-base.top1.mean()),delta_recall25=float(g.recall25.mean()-base.recall25.mean()))
  a=df[(df.panel==panel)&(df.arm=='mass')&(df.step==2400)].sort_values('index');b=df[(df.panel==panel)&(df.arm=='mixture')&(df.step==2400)].sort_values('index');d=b.mrr25.to_numpy()-a.mrr25.to_numpy()
  comparisons[f'{panel}/mixture-mass']=dict(delta_mrr25=float(d.mean()),ci95_scaffold=interval(d,a.scaffold))
 controls={}
 for step,arm in paths:
  native=df[(df.panel=='internal')&(df.arm==arm)&(df.step==step)&df['index'].isin(idx)].sort_values('index')
  swapped=df[(df.panel=='swap')&(df.arm==arm)&(df.step==step)].sort_values('index');assert len(native)==len(swapped)==29
  controls[f'{step}/{arm}']=dict(n=29,native_mrr25=float(native.mrr25.mean()),swapped_mrr25=float(swapped.mrr25.mean()),difference=float(native.mrr25.mean()-swapped.mrr25.mean()))
 d= comparisons['internal/mixture-mass']['delta_mrr25'];gain=comparisons['internal/mixture-frozen']['delta_mrr25'];ca=controls['2400/mixture']['difference']
 if d>0 and gain>0 and ca>0:decision='MIXTURE_EXPLORATORY_SIGNAL_REQUIRES_REPLICATION_AND_BASE_INCREMENT'
 elif comparisons['internal/mass-frozen']['delta_mrr25']>0 and controls['2400/mass']['difference']>0:decision='MASS_EXPLORATORY_SIGNAL_MIXTURE_NOT_ESTABLISHED'
 else:decision='NO_USEFUL_MATCHED_PILOT_GAIN_INSPECT_OBJECTIVE_AND_REPRESENTATION'
 result=dict(status='COMPLETE_AUDITED_COMPONENT_PILOT',utc=utc(),seconds=time.monotonic()-started,decision=decision,
  metrics=summary,comparisons=comparisons,spectral_controls=controls,pools=pool_stats,baseline_replay_max_abs_error=replay,
  training=done,limits=['One seed, observed internal development used in R33 pretraining and R34 checkpoint selection','No full-public-base increment measured','No fresh or sealed confirmation','Train/COCONUT catalogue includes query structures by construction; mass gate can still miss','29compatible controls are diagnostic only'],
  submission=False,files={'per_query.csv':sha(HERE/'per_query.csv'),'evaluate.py':sha(Path(__file__))})
 save(HERE/'RESULTS.json',result)
 cycle=read(ROOT/'experiments/research_cycle_20261104.json')
 cycle.update(updated_utc=utc(),current_experiment='R63',active_process=False,next_action='REVIEW_R63_FIXED_ENDPOINT_AND_CHOOSE_OBJECTIVE_OR_REPRESENTATION_TEST')
 cycle['coordinator']=dict(experiment='R63',active=False,single_job_only=True,no_submissions=True)
 for e in cycle['experiments']:
  if e['id']=='R63':e.update(stage='COMPLETE_AUDITED_COMPONENT_PILOT',scientific_status=decision)
 save(ROOT/'experiments/research_cycle_20261104.json',cycle)
 with (ROOT/'experiments/STATUS.txt').open('a',encoding='utf-8') as f:f.write('\n\n'+utc()+' R63 COMPLETE_AUDITED_COMPONENT_PILOT: '+decision+';internal512,fit128,compatiblecontrols29;no fresh confirmation/fullbaseincrement/submission/reserve;remindersPAUSED.\n')
 log('R63_RESULTS',decision=decision,comparisons=comparisons)
if __name__=='__main__':main()
