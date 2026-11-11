"""Freeze rankings first; evaluate only previously observed development panels."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
from evaluate import metric,interval
import ast,numpy as np,pandas as pd,pyarrow as pa
pa.set_cpu_count(1);pa.set_io_thread_count(1)
sys.path.append(str(R35))
from retrieval import window
T=HERE/'transfer';R37=HERE.parent/'r37_strong_base_transfer';R10=HERE.parent/'r10_r8_confirmation_0479_gpu'

def public_functions():
 # Exact archived functions, isolated from R37's path globals and old runners.
 tree=ast.parse((R37/'core.py').read_text(encoding='utf-8'));names={'model_ranks','fuse','metric'}
 nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names];assert len(nodes)==3
 ns={'np':np};exec(compile(ast.Module(body=nodes,type_ignores=[]),str(R37/'core.py'),'exec'),ns)
 return ns['fuse'],ns['metric']

def global_vectors():
 base=np.load(HERE/'predictions/0000_frozen_fit_check.npy').astype(float)
 return {a:(np.load(HERE/f'predictions/2400_{a}_fit_check.npy').astype(float)-base).mean(0) for a in ('mass','mixture')}

def logits(panel,mu):
 path=R34/'evaluation/development/best_internal_pretrained_logits.npy' if panel=='outer' else R37/'predictions/pretrained_query_logits.npy'
 base=np.load(path,mmap_mode='r');z={'frozen':base}
 for a in ('mass','mixture'):
  z[a]=np.load(T/f'predictions/{a}_{panel}.npy',mmap_mode='r')
  z[a+'_global']=np.asarray(base,float)+mu[a]
 return z

def freeze_outer(mu):
 cat=pd.read_parquet(R35/'catalogue/representations.parquet');fp=np.load(R35/'catalogue/fingerprints.npy',mmap_mode='r')
 keys,grp=np.unique(cat.key.to_numpy(),return_inverse=True);mass=cat.mass.to_numpy();order=np.argsort(mass,kind='stable');masses=mass[order]
 query=np.load(R35/'inputs/development_observed.npz');z=logits('outer',mu);names=list(z);buffers={a:[] for a in z};allids=[];offsets=[0]
 previous=np.load(R35/'ranking/development_union_20_pretrained.npz');maximum_error=0.
 for q in range(4096):
  ix=window(masses,order,query['neutral'][q],query['precursor'][q],20);ids,inv=np.unique(grp[ix],return_inverse=True)
  scores=np.unpackbits(np.asarray(fp[ix]),axis=1).astype(float)@np.column_stack([np.asarray(z[a][q],float) for a in names])
  for j,a in enumerate(names):
   val=np.full(len(ids),-np.inf);np.maximum.at(val,inv,scores[:,j]);buffers[a].append(val)
   if a=='frozen':
    lo,hi=previous['offsets'][q:q+2];ii=previous['ids'][lo:hi];ss=previous['scores'][lo:hi];o=np.argsort(ii)
    assert np.array_equal(ids,ii[o]);maximum_error=max(maximum_error,float(np.max(abs(val-ss[o]))) if len(ids) else 0.)
  allids.append(ids);offsets.append(offsets[-1]+len(ids))
  if q%512==0:log('TRANSFER_OUTER_SCORE',queries=q)
 assert maximum_error<1e-8,maximum_error
 path=T/'outer_scores.npz';np.savez_compressed(path,ids=np.concatenate(allids),offsets=np.array(offsets),**{a:np.concatenate(v) for a,v in buffers.items()})
 return keys,path,maximum_error

def freeze_external(mu):
 pools=read(R37/'inputs/candidate_pools.json');fp=np.load(R37/'inputs/fingerprints.npy');z=logits('external_query',mu)
 fuse,order_metric=public_functions();orders={a:[] for a in z};orders['public_base']=[];offsets=[0]
 old=np.load(R37/'predictions/candidate_scores.npz');grid=np.load(R37/'predictions/ranking_grid.npz');maximum_error=0.
 for q,pool in enumerate(pools):
  reps=np.array(sorted({r for item in pool['identities'] for r in item['representations']}),int);where={int(r):j for j,r in enumerate(reps)}
  scores=np.unpackbits(fp[reps],axis=1).astype(float)@np.column_stack([np.asarray(v[q],float) for v in z.values()])
  lo,hi=old['offsets'][q:q+2]
  for j,a in enumerate(z):
   grouped=np.array([max(scores[where[r],j] for r in item['representations']) for item in pool['identities']]);order=fuse(pool,grouped,'fp',.10)
   if a=='frozen':
    maximum_error=max(maximum_error,float(np.max(abs(grouped-old['fp'][lo:hi]))));assert np.array_equal(order,grid['fp'][2,lo:hi])
   orders[a].append(order)
  orders['public_base'].append(np.arange(len(pool['identities']),dtype=np.int32));offsets.append(offsets[-1]+len(pool['identities']))
 assert maximum_error<1e-8,maximum_error
 path=T/'external_orders.npz';np.savez_compressed(path,offsets=np.array(offsets),**{a:np.concatenate(v) for a,v in orders.items()})
 return pools,path,maximum_error

def contrast(df,panel,a,b,mask=None):
 d=df[df.panel==panel]
 if mask is not None:d=d[d['index'].isin(mask)]
 aa=d[d.arm==a].sort_values('index');bb=d[d.arm==b].sort_values('index');assert np.array_equal(aa['index'],bb['index'])
 delta=aa.mrr25.to_numpy()-bb.mrr25.to_numpy()
 return dict(n=len(aa),delta_mrr25=float(delta.mean()),ci95=interval(delta,aa.scaffold),improved=int((delta>0).sum()),harmed=int((delta<0).sum()),
  delta_top1=float(aa.top1.mean()-bb.top1.mean()),delta_recall25=float(aa.recall25.mean()-bb.recall25.mean()))

def main():
 start=time.monotonic();assert not(T/'RESULTS.json').exists();pred=read(T/'PREDICTION_FREEZE.json')
 for n,h in pred['files'].items():assert sha(T/n)==h
 for n,h in read(T/'INPUT_FREEZE.json')['sources'].items():assert sha(ROOT/n)==h,n
 mu=global_vectors();keys,outerpath,outererr=freeze_outer(mu);pools,externalpath,exterr=freeze_external(mu)
 save(T/'RANKING_FREEZE.json',dict(utc=utc(),files={p.name:sha(p) for p in (outerpath,externalpath)},query_labels_read=False,
  archived_outer_replay_n=4096,archived_external_order_replay_n=512,maximum_outer_score_error=outererr,maximum_external_score_error=exterr,alpha=.10,alpha_search=False))
 # Only now join already observed labels. The R10 historical split name is not
 # a claim that its previously opened panel has become a fresh confirmation.
 save(T/'LABEL_JOIN.json',dict(utc=utc(),ranking_freeze_sha256=sha(T/'RANKING_FREEZE.json'),observed_development_only=True,
  label_sources={str(p.relative_to(ROOT)):sha(p) for p in [R32/'data/training_identities.parquet',R34/'inputs/development_ids.npy',R10/'upload/labels.json',R10/'output/r10_complete.json']}))
 meta=pd.read_parquet(R32/'data/training_identities.parquet');ids=np.load(R34/'inputs/development_ids.npy');role=np.load(R34/'inputs/identity_role.npy');assert (role[ids]==2).all()
 labels={r['molecule_id']:r for r in read(R10/'upload/labels.json')};rows=[];arr=np.load(outerpath);names=[n for n in arr.files if n not in ('ids','offsets')]
 for q,identity in enumerate(ids):
  lo,hi=arr['offsets'][q:q+2];kk=keys[arr['ids'][lo:hi]];t=str(meta.iloc[int(identity)].key);hit=np.flatnonzero(kk==t);true=int(hit[0]) if len(hit) else None
  for a in names:
   m=metric(arr[a][lo:hi],true);rows.append(dict(panel='outer4096',index=q,arm=a,key=t,scaffold=str(meta.iloc[int(identity)].scaffold_group),mrr25=float(m[0]),top1=float(m[1]),recall25=float(m[2]),truth_present=true is not None))
 arr=np.load(externalpath);_,order_metric=public_functions();historical=[]
 for q,pool in enumerate(pools):
  lab=labels[pool['molecule_id']];kk=[v['key'] for v in pool['identities']];true=kk.index(lab['key']) if lab['key'] in kk else -1;lo,hi=arr['offsets'][q:q+2]
  if lab['split']=='confirmation':historical.append(q)
  for a in arr.files:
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
