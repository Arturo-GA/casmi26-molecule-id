"""Bounded paired fine-tuning, then freeze predictions before CPU evaluation."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import common as c
sys.path.extend([str(c.R34),str(c.R32)])
import os,time,json,gc,msvcrt,traceback,subprocess
import numpy as np,torch
from torch.nn import functional as F
import runtime as old
from foundation_model import SpectrumFoundation,make_blocks
from training_io import TrainingData
os.environ['CUDA_CACHE_PATH']=str(c.HERE/'cache/cuda')

def verify():
 p=c.read(c.HERE/'PREPARED.json');assert p['comparison_gate']
 for name,digest in p['source_pins'].items():assert c.sha(c.ROOT/name)==digest,name
 for name,digest in p['input_pins'].items():assert c.sha(c.HERE/'inputs'/name)==digest,name
 return p

def load():
 old.torch_settings(torch);c.disk();cfg=c.read(c.HERE/'config.json')
 data=TrainingData(c.R32/'data');contract=old.Targets()
 ck=torch.load(c.R34/'models/pretrained_best_internal.pt',map_location='cpu',weights_only=False)
 nets={}
 for arm in ('mass','mixture'):
  n=SpectrumFoundation(**cfg['model']);n.load_state_dict(ck['model'])
  for module in [n.retrieval,n.mask_decoder,n.mask_mass,n.mask_residual,n.mask_intensity]:
   for p in module.parameters():p.requires_grad_(False)
  nets[arm]=n.to('cuda')
 assert old.digest_model(nets['mass'])==old.digest_model(nets['mixture'])
 return cfg,data,contract,nets

def batch(data,pairs,fit=False):
 rows=np.asarray(pairs).reshape(-1)
 if fit:assert (data.arrays['role'][rows]==0).all()
 return make_blocks(data.spectra(rows),data.arrays['conditions'][rows],data.arrays['adduct'][rows],data.arrays['instrument'][rows],device='cuda',layout_seed=0)

def target(contract,data,pairs,candidates,positive):
 ids=np.asarray(data.arrays['molecule'][pairs[:,0]],int);assert np.array_equal(ids,data.arrays['molecule'][pairs[:,1]])
 assert np.array_equal(candidates[np.arange(len(ids)),positive],ids)
 valid=candidates>=0;assert (contract.role[candidates[valid]]==0).all()
 t=contract.get(ids,require_fit=True);safe=np.maximum(candidates,0)
 t.update(candidates=torch.tensor(np.unpackbits(contract.fp[safe],axis=-1).astype(np.float32),device='cuda'),
  candidate_valid=torch.tensor(valid,device='cuda'),positive=torch.tensor(positive,device='cuda'))
 return t

def loss_terms(out,t,contract,cfg):
 weighted,z,props=contract.outputs(out);n=len(t['fp']);assert len(z)==2*n
 fp=F.binary_cross_entropy_with_logits(weighted[:,contract.fp_active],t['fp'].repeat_interleave(2,0)[:,contract.fp_active],pos_weight=contract.weight[contract.fp_active])
 prop=F.smooth_l1_loss(props[:,contract.prop_active],t['properties'].repeat_interleave(2,0)[:,contract.prop_active])
 scores=torch.einsum('bd,bkd->bk',z.reshape(n,2,-1).mean(1),t['candidates'])/cfg['ranking_temperature']
 scores=scores.masked_fill(~t['candidate_valid'],-1e9)
 rank=F.cross_entropy(scores,t['positive']);total=fp+prop+cfg['ranking_weight']*rank
 return total,dict(fingerprint=fp,properties=prop,ranking=rank)

def grad_audit(net,b,t,contract,cfg):
 net.eval();out=net(b,decode_masked=False);loss,terms=loss_terms(out,t,contract,cfg)
 params=[p for p in net.parameters() if p.requires_grad];vectors={}
 for name,value in terms.items():
  gs=torch.autograd.grad(value,params,retain_graph=True,allow_unused=True)
  vectors[name]=torch.cat([(g if g is not None else torch.zeros_like(p)).reshape(-1) for g,p in zip(gs,params)])
 aux=vectors['fingerprint']+vectors['properties'];rank=vectors['ranking']*cfg['ranking_weight']
 an=float(aux.norm());rn=float(rank.norm());den=an*rn
 r=dict(losses={k:float(v.detach()) for k,v in terms.items()},gradient_norms={k:float(v.norm()) for k,v in vectors.items()},
        weighted_ranking_norm=rn,auxiliary_norm=an,ranking_auxiliary_cosine=float(rank.dot(aux)/den) if den else None,
        weighted_rank_to_aux_ratio=rn/an if an else None)
 del vectors,out,terms,loss,aux,rank;gc.collect();return r

def boundaries(data,pairs):
 out=[0];size=blocks=0
 for i,p in enumerate(pairs):
  n=int(((data.lengths[p]+127)//128).sum())
  if size and (size==16 or blocks+n>128):out.append(i);size=blocks=0
  size+=1;blocks+=n
 out.append(len(pairs));return out

@torch.no_grad()
def predict(net,data,contract,pairs):
 net.eval();result=np.empty((len(pairs),4096),np.float32);bounds=boundaries(data,pairs)
 for lo,hi in zip(bounds[:-1],bounds[1:]):
  out=net(batch(data,pairs[lo:hi]),decode_masked=False);_,z,_=contract.outputs(out)
  z=z.reshape(hi-lo,2,-1).mean(1);assert torch.isfinite(z).all();result[lo:hi]=z.cpu().numpy()
 return result

def preflight():
 assert not(c.HERE/'PREFLIGHT.json').exists();started=time.monotonic();verify();cfg,data,contract,nets=load()
 pairs=np.load(c.HERE/'inputs/train_pairs.npy');bounds=np.load(c.HERE/'inputs/train_bounds.npy')
 cand={a:np.load(c.HERE/f'inputs/{a}_candidates.npy') for a in nets};pos={a:np.load(c.HERE/f'inputs/{a}_positive.npy') for a in nets}
 # Score replay on previously observed fixed internal queries, not new labels.
 vp=np.load(c.HERE/'inputs/internal_pairs.npy')[:8];positions=np.load(c.HERE/'inputs/internal_positions.npy')[:8]
 z=predict(nets['mass'],data,contract,vp);expected=np.load(c.R34/'evaluation/internal/epoch08_pretrained_logits.npy',mmap_mode='r')[positions]
 err=float(np.max(np.abs(z-expected)));assert err<2e-4,('checkpoint_prediction_replay',err)
 other=predict(nets['mixture'],data,contract,vp);assert np.array_equal(z,other)
 lo,hi=map(int,bounds[:2]);b=batch(data,pairs[lo:hi],fit=True);gradients={}
 for arm,net in nets.items():gradients[arm]=grad_audit(net,b,target(contract,data,pairs[lo:hi],cand[arm][lo:hi],pos[arm][lo:hi]),contract,cfg)
 cost=np.array([((data.lengths[pairs[lo:hi]]+127)//128).sum() for lo,hi in zip(bounds[:-1],bounds[1:])]);worst=int(cost.argmax())
 rates=[]
 for bi in [0,worst]:
  lo,hi=map(int,bounds[bi:bi+2]);b=batch(data,pairs[lo:hi],fit=True);ts=time.monotonic()
  for arm,net in nets.items():
   net.train();opt=torch.optim.AdamW([p for p in net.parameters() if p.requires_grad],**cfg['optimizer']);opt.zero_grad(set_to_none=True)
   t=target(contract,data,pairs[lo:hi],cand[arm][lo:hi],pos[arm][lo:hi]);out=net(b,decode_masked=False);loss,terms=loss_terms(out,t,contract,cfg)
   assert torch.isfinite(loss);loss.backward();norm=torch.nn.utils.clip_grad_norm_([p for p in net.parameters() if p.requires_grad],1,error_if_nonfinite=True);opt.step()
   del opt,out,loss,terms,t
  torch.cuda.synchronize();rates.append(time.monotonic()-ts)
 result=dict(status='PASS_DISCARDED_TECHNICAL_UPDATES',utc=c.utc(),seconds=time.monotonic()-started,
   checkpoint_replay_max_abs_error=err,identical_initial_arm_logits=True,gradient_diagnostics=gradients,worst_batch_blocks=int(cost.max()),
   technical_paired_step_seconds=rates,peak_allocated_gib=torch.cuda.max_memory_allocated()/1024**3,
   peak_reserved_gib=torch.cuda.max_memory_reserved()/1024**3,discarded_updates=True,sealed_read=False,files={p.name:c.sha(p) for p in [Path(__file__),c.HERE/'common.py',c.HERE/'PREPARED.json',c.HERE/'config.json']})
 assert result['peak_reserved_gib']<=6
 c.save(c.HERE/'PREFLIGHT.json',result);c.state('PREFLIGHT_PASSED',active_process=False,training_started=False)
 c.log('PREFLIGHT_PASS',seconds=result['seconds'],peak_gib=result['peak_reserved_gib'],replay_error=err,step_seconds=rates)

def evaluate_prediction_only(nets,data,contract,step):
 outdir=c.HERE/'predictions';outdir.mkdir(exist_ok=True);paths=[]
 for panel in ('internal','fit_check','swap'):
  pairs=np.load(c.HERE/f'inputs/{panel}_pairs.npy')
  for arm,net in nets.items():
   p=outdir/f'{step:04d}_{arm}_{panel}.npy';assert not p.exists();np.save(p,predict(net,data,contract,pairs));paths.append(p)
 return paths

def train():
 lock=(c.HERE/'training.lock').open('a+b');lock.seek(0)
 if not lock.read(1):lock.write(b'0');lock.flush()
 lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
 assert not(c.HERE/'STARTED.json').exists(),'Never restart completed/interrupted work without reconciliation'
 freeze=c.read(c.HERE/'RUN_FREEZE.json')
 for n,h in freeze['files'].items():assert c.sha(c.HERE/n)==h,n
 assert c.read(c.HERE/'PREFLIGHT.json')['status']=='PASS_DISCARDED_TECHNICAL_UPDATES'
 verify();cfg,data,contract,nets=load();started=time.monotonic()
 c.save(c.HERE/'STARTED.json',dict(utc=c.utc(),pid=os.getpid(),freeze_sha256=c.sha(c.HERE/'RUN_FREEZE.json'),active=True))
 c.state('TRAINING_INITIAL_EVALUATION',active_process=True,pid=os.getpid(),step=0,total_steps=cfg['total_steps'],training_started=True)
 outputs=evaluate_prediction_only({'frozen':nets['mass']},data,contract,0)
 opts={a:torch.optim.AdamW([p for p in n.parameters() if p.requires_grad],**cfg['optimizer']) for a,n in nets.items()}
 pairs=np.load(c.HERE/'inputs/train_pairs.npy');bounds=np.load(c.HERE/'inputs/train_bounds.npy')
 cand={a:np.load(c.HERE/f'inputs/{a}_candidates.npy') for a in nets};pos={a:np.load(c.HERE/f'inputs/{a}_positive.npy') for a in nets}
 logfile=(c.HERE/'training.jsonl').open('x',encoding='utf-8');presentations=0
 for step,(lo,hi) in enumerate(zip(bounds[:-1],bounds[1:]),1):
  assert time.monotonic()-started<5400,'Bounded pilot exceeded90min; preserve and inspect, no automatic restart'
  b=batch(data,pairs[lo:hi],fit=True);record={'step':step}
  for arm,net in nets.items():
   net.train();torch.manual_seed(cfg['seed']+step);torch.cuda.manual_seed_all(cfg['seed']+step);opt=opts[arm];opt.zero_grad(set_to_none=True)
   t=target(contract,data,pairs[lo:hi],cand[arm][lo:hi],pos[arm][lo:hi]);out=net(b,decode_masked=False);loss,terms=loss_terms(out,t,contract,cfg)
   assert torch.isfinite(loss);loss.backward();norm=torch.nn.utils.clip_grad_norm_([p for p in net.parameters() if p.requires_grad],1,error_if_nonfinite=True);opt.step()
   record[arm]={k:float(v.detach()) for k,v in terms.items()};record[arm].update(total=float(loss.detach()),gradient_norm=float(norm.detach()))
   del out,loss,terms,t
  presentations+=int((hi-lo)*2);record.update(elapsed_seconds=time.monotonic()-started,view_presentations_per_arm=presentations)
  logfile.write(json.dumps(record)+'\n')
  if step%50==0:
   logfile.flush();c.disk();c.state('TRAINING',active_process=True,pid=os.getpid(),step=step,total_steps=cfg['total_steps'],elapsed_seconds=record['elapsed_seconds'],view_presentations_per_arm=presentations)
   c.log('TRAINING',step=step,seconds=record['elapsed_seconds'])
  if step in (1200,2400):outputs+=evaluate_prediction_only(nets,data,contract,step)
 logfile.flush();logfile.close();models=c.HERE/'models';models.mkdir(exist_ok=True)
 for arm,net in nets.items():
  p=models/f'{arm}_step2400.pt';torch.save(dict(model=net.state_dict(),step=2400,arm=arm,run_freeze_sha256=c.sha(c.HERE/'RUN_FREEZE.json')),p);outputs.append(p)
 result=dict(status='TRAINED_PREDICTIONS_FROZEN_BEFORE_EVALUATION',utc=c.utc(),seconds=time.monotonic()-started,steps=2400,view_presentations_per_arm=presentations,
  peak_allocated_gib=torch.cuda.max_memory_allocated()/1024**3,peak_reserved_gib=torch.cuda.max_memory_reserved()/1024**3,
  files={str(p.relative_to(c.HERE)):c.sha(p) for p in outputs},no_sealed_read=True,no_submission=True)
 c.save(c.HERE/'TRAINING_COMPLETE.json',result);c.state('TRAINED_PENDING_CPU_AUDIT',active_process=True,pid=os.getpid(),step=2400)
 # Release GPU before the bounded CPU evaluator. There is one coordinator only.
 del nets,opts,contract,data;gc.collect();torch.cuda.empty_cache()
 subprocess.run([str(c.CPU),'-X','utf8','-I','-B',str(c.HERE/'evaluate.py')],cwd=str(c.ROOT),check=True,timeout=900)
 c.state('COMPLETE_AUDITED_COMPONENT_PILOT',active_process=False,pid=os.getpid(),step=2400,results='RESULTS.json')

if __name__=='__main__':
 try:
  if sys.argv[1]=='preflight':preflight()
  elif sys.argv[1]=='train':train()
  else:raise ValueError('expected preflight or train')
 except Exception as exc:
  c.state('FAILED_INSPECT_BEFORE_ANY_RESTART',active_process=False,pid=os.getpid(),error=repr(exc),traceback=traceback.format_exc());raise
