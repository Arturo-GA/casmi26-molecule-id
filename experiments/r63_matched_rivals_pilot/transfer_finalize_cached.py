"""Finish unchanged frozen-rank evaluation, loading each compressed array once."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from transfer_evaluate import *

def load_once(path):
 with np.load(path,allow_pickle=False) as z:return {k:z[k] for k in z.files}

def main():
 start=time.monotonic();assert not(T/'RESULTS.json').exists()
 for manifest in ['PREDICTION_FREEZE.json','RANKING_FREEZE.json']:
  for n,h in read(T/manifest)['files'].items():assert sha(T/n)==h,n
 for n,h in read(T/'INPUT_FREEZE.json')['sources'].items():assert sha(ROOT/n)==h,n
 for n,h in read(T/'LABEL_JOIN.json')['label_sources'].items():assert sha(ROOT/n)==h,n
 keys=np.unique(pd.read_parquet(R35/'catalogue/representations.parquet',columns=['key']).key.to_numpy())
 outerpath=T/'outer_scores.npz';externalpath=T/'external_orders.npz';pools=read(R37/'inputs/candidate_pools.json')
 # Only now join already observed labels. The R10 historical split name is not
 # a claim that its previously opened panel has become a fresh confirmation.
 save(T/'LABEL_JOIN_IO_REPLAY.json',dict(utc=utc(),ranking_freeze_sha256=sha(T/'RANKING_FREEZE.json'),observed_development_only=True,
  label_sources={str(p.relative_to(ROOT)):sha(p) for p in [R32/'data/training_identities.parquet',R34/'inputs/development_ids.npy',R10/'upload/labels.json',R10/'output/r10_complete.json']}))
 meta=pd.read_parquet(R32/'data/training_identities.parquet');ids=np.load(R34/'inputs/development_ids.npy');role=np.load(R34/'inputs/identity_role.npy');assert (role[ids]==2).all()
 labels={r['molecule_id']:r for r in read(R10/'upload/labels.json')};rows=[];arr=load_once(outerpath);names=[n for n in arr.keys() if n not in ('ids','offsets')]
 for q,identity in enumerate(ids):
  lo,hi=arr['offsets'][q:q+2];kk=keys[arr['ids'][lo:hi]];t=str(meta.iloc[int(identity)].key);hit=np.flatnonzero(kk==t);true=int(hit[0]) if len(hit) else None
  for a in names:
   m=metric(arr[a][lo:hi],true);rows.append(dict(panel='outer4096',index=q,arm=a,key=t,scaffold=str(meta.iloc[int(identity)].scaffold_group),mrr25=float(m[0]),top1=float(m[1]),recall25=float(m[2]),truth_present=true is not None))
 arr=load_once(externalpath);_,order_metric=public_functions();historical=[]
 for q,pool in enumerate(pools):
  lab=labels[pool['molecule_id']];kk=[v['key'] for v in pool['identities']];true=kk.index(lab['key']) if lab['key'] in kk else -1;lo,hi=arr['offsets'][q:q+2]
  if lab['split']=='confirmation':historical.append(q)
  for a in arr.keys():
   if a=='offsets':continue
   m,rank=order_metric(arr[a][lo:hi],true);rows.append(dict(panel='external512',index=q,arm=a,key=lab['key'],scaffold=lab['scaffold'],mrr25=float(m[0]),top1=float(m[1]),recall25=float(m[3]),truth_present=true>=0))
 df=pd.DataFrame(rows);df.to_csv(T/'per_query.csv',index=False);assert len(historical)==384
 hist=df[(df.panel=='external512')&df['index'].isin(historical)]
 base=hist[hist.arm=='public_base'];assert int(base.top1.sum())==132 and int(base.recall25.sum())==251
 oldbase=read(R10/'output/r10_complete.json')['metrics']['baseline']['mrr25'];assert abs(base.mrr25.mean()-oldbase)<1e-12
 reports={f'{panel}/{a}':dict(n=len(g),mrr25=float(g.mrr25.mean()),top1=float(g.top1.mean()),recall25=float(g.recall25.mean()),truth_in_context=int(g.truth_present.sum())) for (panel,a),g in df.groupby(['panel','arm'])}
 for a,g in hist.groupby('arm'):reports['historical384/'+a]=dict(n=len(g),mrr25=float(g.mrr25.mean()),top1=float(g.top1.mean()),recall25=float(g.recall25.mean()))
 comparisons={}
 for panel in ('outer4096','external512'):
  for a in ('mass','mixture'):
   for b in ('frozen',a+'_global')+ (('public_base',) if panel=='external512' else ()):
    comparisons[f'{panel}/{a}-{b}']=contrast(df,panel,a,b)
  comparisons[f'{panel}/mixture-mass']=contrast(df,panel,'mixture','mass')
 for a in ('mass','mixture'):
  for b in ('frozen','public_base'):comparisons[f'historical384/{a}-{b}']=contrast(df,'external512',a,b,historical)
 anyouter=any(comparisons[f'outer4096/{a}-frozen']['delta_mrr25']>0 for a in ('mass','mixture'))
 anyexternal=any(comparisons[f'external512/{a}-frozen']['ci95'][0]>0 and comparisons[f'external512/{a}-public_base']['ci95'][0]>0 for a in ('mass','mixture'))
 decision='EXPLORATORY_EXTERNAL_INCREMENT_NEEDS_FULL0480_AND_REPLICATION' if anyexternal else 'OWN_TRANSFER_WITHOUT_ESTABLISHED_EXTERNAL_BASE_INCREMENT' if anyouter else 'FROZEN_TRANSFER_NOT_ESTABLISHED'
 result=dict(status='COMPLETE_AUDITED_FROZEN_TRANSFER',utc=utc(),seconds=time.monotonic()-start,decision=decision,reports=reports,comparisons=comparisons,
  primary_endpoint='frozen_step2400',new_training=False,weight_search=False,submission=False,sealed_read=False,
  caveats=['Both panels are previously observed development; outer was involved in R33 pretraining selection','External historical base0.479 has ICE/GL support limitation and unknown CE; not full0.480','One training seed; no replica or matched legacy continuation yet','External candidate set fixed; cannot establish new catalogue coverage'],
  source_freeze_sha256=sha(T/'INPUT_FREEZE.json'),ranking_freeze_sha256=sha(T/'RANKING_FREEZE.json'),per_query_sha256=sha(T/'per_query.csv'))
 save(T/'RESULTS.json',result)
 cycle=read(ROOT/'experiments/research_cycle_20261104.json');cycle.update(updated_utc=utc(),current_experiment='R63-B',active_process=False,next_action='REVIEW_FROZEN_TRANSFER_THEN_MATCHED_CONTINUATION_OR_REPRESENTATION_TEST')
 cycle['coordinator']=dict(experiment='R63-B',active=False,single_job_only=True,no_submissions=True)
 for e in cycle['experiments']:
  if e['id']=='R63-B':e.update(stage='COMPLETE_AUDITED_FROZEN_TRANSFER',scientific_status=decision)
 save(ROOT/'experiments/research_cycle_20261104.json',cycle)
 with (ROOT/'experiments/STATUS.txt').open('a',encoding='utf-8') as f:f.write('\n\n'+utc()+' R63-B COMPLETE: '+decision+';frozen2400,outer4096/R10observed512;no newtraining/full0480claim/submission/reserve;remindersPAUSED.\n')
 log('TRANSFER_RESULTS',decision=decision,comparisons=comparisons)
if __name__=='__main__':main()
