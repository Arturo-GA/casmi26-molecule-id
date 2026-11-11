"""Single bounded inference coordinator, no training and no model selection."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import common as c
import gpu as old
import numpy as np,torch,os,time,gc,msvcrt,traceback,subprocess
T=c.HERE/'transfer';R37=c.HERE.parent/'r37_strong_base_transfer'
def state(stage,**kw):c.save(T/'state.json',dict(experiment='R63-B',stage=stage,utc=c.utc(),**kw))
def sources():
 paths=[Path(__file__),c.HERE/'transfer_evaluate.py',T/'PROTOCOL.txt',c.HERE/'gpu.py',c.HERE/'common.py',c.HERE/'evaluate.py',c.HERE/'RUN_FREEZE.json',c.HERE/'PREPARED.json',c.HERE/'TRAINING_COMPLETE.json',c.HERE/'POST_DIAGNOSTIC.json',c.HERE/'REVIEWED_RESULTS.txt']
 paths += [c.R34/'inputs'/n for n in ('development_pairs.npy','development_ids.npy','development_boundaries.npy','identity_role.npy','target_statistics.json')]
 paths += [c.R34/'models/pretrained_best_internal.pt',c.R34/'evaluation/development/best_internal_pretrained_logits.npy',c.R35/'inputs/development_observed.npz',c.R35/'ranking/development_union_20_pretrained.npz',c.R35/'catalogue/representations.parquet',c.R35/'catalogue/fingerprints.npy']
 paths += [R37/'inputs'/n for n in ('spectra.npz','query_ids.json','candidate_pools.json','fingerprints.npy')]
 paths += [R37/'predictions'/n for n in ('pretrained_spectral_logits.npy','pretrained_query_logits.npy','candidate_scores.npz','ranking_grid.npz')]
 paths += [R37/'core.py']
 paths += [c.HERE/'predictions'/n for n in ('0000_frozen_fit_check.npy','2400_mass_fit_check.npy','2400_mixture_fit_check.npy','2400_mass_internal.npy','2400_mixture_internal.npy')]
 paths += [c.HERE/'inputs/internal_pairs.npy']
 paths += [c.HERE/f'models/{a}_step2400.pt' for a in ('mass','mixture')]
 return paths
def external_batch(x,rows):
 o=x['offsets'];return old.make_blocks([x['spectra'][o[i]:o[i+1]] for i in rows],x['conditions'][rows],x['adduct'][rows],x['instrument'][rows],device='cuda')
@torch.no_grad()
def main():
 lock=(T/'run.lock').open('a+b');lock.seek(0)
 if not lock.read(1):lock.write(b'0');lock.flush()
 lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
 assert not(T/'STARTED.json').exists(),'Reconcile existing receipt; do not rerun'
 c.disk();old.verify();began=time.monotonic()
 source_pins={str(p.relative_to(c.ROOT)):c.sha(p) for p in sources()}
 c.save(T/'INPUT_FREEZE.json',dict(utc=c.utc(),sources=source_pins,no_outcome_access=True))
 c.save(T/'STARTED.json',dict(utc=c.utc(),pid=os.getpid(),single_run=True,training=False))
 state('GPU_PREFLIGHT',active_process=True,pid=os.getpid())
 cfg,data,contract,nets=old.load();pairs=np.load(c.R34/'inputs/development_pairs.npy');bounds=np.load(c.R34/'inputs/development_boundaries.npy')
 with np.load(R37/'inputs/spectra.npz',allow_pickle=False) as z:ext={k:z[k] for k in z.files}
 errors={};base=nets['mass'];base.eval()
 errors['R34_outer']=float(np.max(np.abs(old.predict(base,data,contract,pairs[:8])-np.load(c.R34/'evaluation/development/best_internal_pretrained_logits.npy',mmap_mode='r')[:8])))
 _,z,_=contract.outputs(base(external_batch(ext,np.arange(12)),decode_masked=False));expected=np.load(R37/'predictions/pretrained_spectral_logits.npy',mmap_mode='r')[:12]
 errors['R34_external']=float(np.max(np.abs(z.cpu().numpy()-expected)));del z
 complete=c.read(c.HERE/'TRAINING_COMPLETE.json')
 for a,net in nets.items():
  path=c.HERE/f'models/{a}_step2400.pt';assert c.sha(path)==complete['files'][str(path.relative_to(c.HERE))]
  ck=torch.load(path,map_location='cpu',weights_only=False);assert ck['step']==2400 and ck['arm']==a;net.load_state_dict(ck['model']);net.eval().requires_grad_(False);del ck
  pp=np.load(c.HERE/'inputs/internal_pairs.npy')[:8];stored=np.load(c.HERE/f'predictions/2400_{a}_internal.npy',mmap_mode='r')[:8]
  errors[a]=float(np.max(np.abs(old.predict(net,data,contract,pp)-stored)))
 assert max(errors.values())<2e-4,errors
 c.save(T/'PREFLIGHT.json',dict(status='PASS_FROZEN_CHECKPOINT_REPLAY',utc=c.utc(),errors=errors,peak_gib=torch.cuda.max_memory_reserved()/1024**3))
 c.log('TRANSFER_PREFLIGHT_PASS',errors=errors)
 dest=T/'predictions';dest.mkdir(exist_ok=True);outputs=[]
 for a,net in nets.items():
  values=np.empty((4096,4096),np.float32)
  for bi,(lo,hi) in enumerate(zip(bounds[:-1],bounds[1:])):
   assert time.monotonic()-began<5400;out=net(old.batch(data,pairs[lo:hi]),decode_masked=False);_,z,_=contract.outputs(out)
   z=z.reshape(hi-lo,2,-1).mean(1);assert torch.isfinite(z).all();values[lo:hi]=z.cpu().numpy()
   if bi%64==0:state('FROZEN_OUTER_INFERENCE',active_process=True,pid=os.getpid(),arm=a,queries_done=int(hi),queries_total=4096)
  path=dest/f'{a}_outer.npy';np.save(path,values);outputs.append(path);del values
  spectral=np.empty((len(ext['query']),4096),np.float32)
  for lo in range(0,len(spectral),16):
   rows=np.arange(lo,min(lo+16,len(spectral)));_,z,_=contract.outputs(net(external_batch(ext,rows),decode_masked=False));spectral[rows]=z.cpu().numpy()
  sums=np.zeros((512,4096),float);np.add.at(sums,ext['query'],spectral.astype(float));counts=np.bincount(ext['query'],minlength=512);assert (counts>0).all()
  for tag,arr in [('external_spectral',spectral),('external_query',(sums/counts[:,None]).astype(np.float32))]:
   assert np.isfinite(arr).all();path=dest/f'{a}_{tag}.npy';np.save(path,arr);outputs.append(path)
  c.log('FROZEN_ARM_COMPLETE',arm=a,elapsed_seconds=time.monotonic()-began)
 c.save(T/'PREDICTION_FREEZE.json',dict(status='PREDICTIONS_FROZEN',utc=c.utc(),seconds=time.monotonic()-began,files={str(p.relative_to(T)):c.sha(p) for p in outputs},peak_gpu_gib=torch.cuda.max_memory_reserved()/1024**3,training=False,query_labels_read=False))
 del nets,base,net,contract,data,out,z;gc.collect();torch.cuda.empty_cache()
 state('CPU_EVALUATION',active_process=True,pid=os.getpid())
 subprocess.run([str(c.CPU),'-X','utf8','-I','-B',str(c.HERE/'transfer_evaluate.py')],cwd=str(c.ROOT),check=True,timeout=900)
 state('COMPLETE_AUDITED_FROZEN_TRANSFER',active_process=False,pid=os.getpid())
if __name__=='__main__':
 try:main()
 except Exception as exc:
  state('FAILED_INSPECT_NO_AUTORETRY',active_process=False,pid=os.getpid(),error=repr(exc),traceback=traceback.format_exc());raise
