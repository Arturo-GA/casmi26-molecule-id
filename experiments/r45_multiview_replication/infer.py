import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from r44_common import *
sys.path.insert(0,str(R42))
from learning import Inputs,Targets,settings,model,torch
os.environ['CUDA_CACHE_PATH']=str(HERE/'cache/cuda')
@torch.inference_mode()
def main():
    assert not (HERE/'prediction_freeze.json').exists();settings();start=time.monotonic();state('INFERRING',active_process=True,pid=os.getpid())
    for p,h in read(HERE/'INPUT_FREEZE.json')['files'].items():assert sha(ROOT/p)==h,p
    view=loadz(HERE/'inputs/views.npz');rows=view['rows'];data=Inputs();contract=Targets();net=model();net.eval().requires_grad_(False)
    lengths=np.diff(data.a['offsets']);bounds=[0];n=blocks=0
    for j,i in enumerate(rows):
        need=int((lengths[i]+127)//128)
        if n and (n>=32 or blocks+need>128):bounds.append(j);n=blocks=0
        n+=1;blocks+=need
    bounds.append(len(rows));logits=np.empty((len(rows),4096),np.float32);features=np.empty((len(rows),320),np.float32);properties=np.empty((len(rows),105),np.float32)
    for bi,(lo,hi) in enumerate(zip(bounds[:-1],bounds[1:])):
        out=net(data.batch(rows[lo:hi]),decode_masked=False);_,value,prop=contract.outputs(out)
        logits[lo:hi]=value.cpu().numpy();features[lo:hi]=out['representation'].cpu().numpy();properties[lo:hi]=prop.cpu().numpy()
        if (bi+1)%128==0:log('INFERENCE_PROGRESS',spectra=int(hi),total=len(rows),seconds=time.monotonic()-start)
    cached=np.load(R34/'evaluation/internal/epoch08_pretrained_logits.npy',mmap_mode='r')[view['query_indices']]
    recomputed=logits[view['pair_slots']].mean(1);error=float(abs(recomputed-cached).max());assert error<.002
    files={}
    for name,value in [('spectral_logits',logits),('features',features),('properties',properties)]:
        assert np.isfinite(value).all();p=HERE/f'predictions/{name}.npy';np.save(p,value);files[p.name]=sha(p)
    result=dict(status='FROZEN_BEFORE_EVALUATION',utc=utc(),files=files,seconds=time.monotonic()-start,spectra=len(rows),
       original_pair_max_logit_error=error,peak_gpu_gib=torch.cuda.max_memory_allocated()/1024**3,cpu_threads=torch.get_num_threads(),query_labels_read=False)
    save(HERE/'prediction_freeze.json',result);state('PREDICTIONS_READY',active_process=False,pid=None);log('INFERENCE_COMPLETE',**result)
if __name__=='__main__':main()
