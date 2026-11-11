import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
import numpy as np
sys.path.insert(0,str(R42))
from learning import Inputs,Targets,settings,model,torch
from torch.nn import functional as F
os.environ['CUDA_CACHE_PATH']=str(HERE/'cache/cuda')
@torch.inference_mode()
def main():
    assert not (HERE/'FIT_CACHE_COMPLETE.json').exists();settings();start=time.monotonic();disk();state('EXTRACTING_FROZEN_FEATURES',active_process=True,pid=os.getpid())
    for p,h in read(HERE/'ENCODER_FREEZE.json')['files'].items():assert sha(ROOT/p)==h,p
    v=loadz(HERE/'inputs/fit_views.npz');rows=v['rows'];data=Inputs();targets=Targets();net=model();net.eval().requires_grad_(False)
    lengths=np.diff(data.a['offsets']);bounds=[0];count=blocks=0
    for j,i in enumerate(rows):
        need=int((lengths[i]+127)//128)
        if count and (count>=32 or blocks+need>128):bounds.append(j);count=blocks=0
        count+=1;blocks+=need
    bounds.append(len(rows));pl=HERE/'cache/fit_logits.incomplete.npy';pf=HERE/'cache/fit_features.incomplete.npy'
    assert not pl.exists() and not pf.exists(),'Preserve partial cache; inspect before any explicit resume'
    logits=np.lib.format.open_memmap(pl,mode='w+',dtype=np.float32,shape=(len(rows),4096));features=np.lib.format.open_memmap(pf,mode='w+',dtype=np.float32,shape=(len(rows),346))
    for bi,(lo,hi) in enumerate(zip(bounds[:-1],bounds[1:])):
        b=data.batch(rows[lo:hi]);out=net(b,decode_masked=False);_,z,_=targets.outputs(out);p=torch.sigmoid(z)
        entropy=-(p*F.logsigmoid(z)+(1-p)*F.logsigmoid(-z)).mean(1)
        quality=torch.stack([entropy,p.sum(1)/128,z.abs().mean(1)/10,(z>0).float().mean(1)],1)
        condition=torch.cat([b['conditions'],F.one_hot(b['adduct'],11).float(),F.one_hot(b['instrument'],5).float()],1)
        feature=torch.cat([out['representation'],condition,quality],1);assert feature.shape[1]==346 and torch.isfinite(z).all() and torch.isfinite(feature).all()
        logits[lo:hi]=z.cpu().numpy();features[lo:hi]=feature.cpu().numpy()
        if (bi+1)%128==0:
            logits.flush();features.flush();elapsed=time.monotonic()-start
            save(HERE/'cache_progress.json',dict(utc=utc(),committed_rows=int(hi),total_rows=len(rows),source_freeze_sha256=sha(HERE/'ENCODER_FREEZE.json')))
            state('EXTRACTING_FROZEN_FEATURES',active_process=True,pid=os.getpid(),spectra_done=int(hi),spectra_total=len(rows),seconds=elapsed,eta_minutes=(len(rows)-hi)*elapsed/hi/60)
            log('CACHE_PROGRESS',spectra=int(hi),total=len(rows),seconds=elapsed)
    logits.flush();features.flush();del logits,features
    final_l=HERE/'cache/fit_logits.npy';final_f=HERE/'cache/fit_features.npy';os.replace(pl,final_l);os.replace(pf,final_f)
    result=dict(status='FROZEN_ENCODER_CACHE_COMPLETE',utc=utc(),seconds=time.monotonic()-start,files={p.relative_to(HERE).as_posix():sha(p) for p in (final_l,final_f)},
      spectra=len(rows),peak_gpu_gib=torch.cuda.max_memory_allocated()/1024**3,cpu_threads=torch.get_num_threads(),encoder_trained_here=False,
      source_freeze_sha256=sha(HERE/'ENCODER_FREEZE.json'))
    save(HERE/'FIT_CACHE_COMPLETE.json',result);state('FIT_CACHE_READY',active_process=False,pid=None);log('FIT_CACHE_COMPLETE',**result)
if __name__=='__main__':main()
