import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from r47_common import *
sys.path.insert(0,str(R42))
from learning import Inputs,Targets,settings,model,torch
sys.path.insert(0,str(R46))
from selector_model import Selector,weights_for,indices,ARMS,SEEDS
os.environ['CUDA_CACHE_PATH']=str(HERE/'cache/cuda')

@torch.inference_mode()
def main():
    assert not (HERE/'prediction_freeze.json').exists();settings();start=time.monotonic();state('INFERRING_FROZEN_MODELS',active_process=True,pid=os.getpid())
    for p,h in read(HERE/'INPUT_FREEZE.json')['files'].items():assert sha(ROOT/p)==h,p
    view=loadz(HERE/'inputs/views.npz');rows=view['rows'];data=Inputs();contract=Targets();net=model();net.eval().requires_grad_(False)
    sizes=np.diff(data.a['offsets']);bounds=[0];n=blocks=0
    for j,row in enumerate(rows):
        need=int((sizes[row]+127)//128)
        if n and (n>=32 or blocks+need>128):bounds.append(j);n=blocks=0
        n+=1;blocks+=need
    bounds.append(len(rows));z=np.empty((len(rows),4096),np.float32);features=np.empty((len(rows),346),np.float32)
    for bi,(lo,hi) in enumerate(zip(bounds[:-1],bounds[1:])):
        out=net(data.batch(rows[lo:hi]),decode_masked=False);_,value,_=contract.outputs(out)
        logits=value.cpu().numpy();p=1/(1+np.exp(-np.clip(logits,-60,60)))
        entropy=(p*np.logaddexp(0,-logits)+(1-p)*np.logaddexp(0,logits)).mean(1)
        quality=np.column_stack([entropy,p.sum(1)/128,abs(logits).mean(1)/10,(logits>0).mean(1)])
        metadata=np.column_stack([data.a['conditions'][rows[lo:hi]],np.eye(11,dtype=np.float32)[data.a['adduct'][rows[lo:hi]]],np.eye(5,dtype=np.float32)[data.a['instrument'][rows[lo:hi]]]])
        z[lo:hi]=logits;features[lo:hi]=np.column_stack([out['representation'].cpu().numpy(),metadata,quality])
        if (bi+1)%128==0:state('INFERRING_FROZEN_MODELS',active_process=True,pid=os.getpid(),spectra_done=int(hi),spectra_total=len(rows))
    reference=np.load(R34/'evaluation/development/best_internal_pretrained_logits.npy',mmap_mode='r')
    replay_error=float(abs(z[view['pair_slots']].mean(1)-reference).max());assert replay_error<.002
    assert np.isfinite(z).all() and np.isfinite(features).all()
    np.save(HERE/'predictions/spectral_logits.npy',z);np.save(HERE/'predictions/features.npy',features);del net
    selection=read(HERE/'SELECTION_COPY.json');weights={};invariance={}
    for arm in ARMS:
        seed_weights=[]
        for seed in SEEDS:
            saved=selection['arms'][arm]['models'][str(seed)];path=ROOT/saved['path'];assert sha(path)==saved['sha256']
            selector=Selector(arm).cuda();selector.load_state_dict(torch.load(path,map_location='cpu',weights_only=False)['model']);selector.eval()
            w=weights_for(selector,features,view['offsets']);weights[f'{arm}_{seed}']=w;seed_weights.append(w)
            ix,mask=indices(view['offsets'],np.arange(32));x=torch.tensor(features[ix],device='cuda');valid=torch.tensor(mask,device='cuda');perm=torch.tensor([5,0,3,1,4,2],device='cuda')
            original=selector(x,valid);reordered=selector(x[:,perm],valid[:,perm]);err=float((reordered-original[:,perm]).abs().max());assert err<2e-6
            invariance[f'{arm}_{seed}']=err;del selector
        weights[arm]=np.mean(np.stack(seed_weights).astype(float),axis=0)
    counts=np.diff(view['offsets']);valid=np.arange(6)[None,:]<counts[:,None];weights['uniform']=valid/counts[:,None]
    for k in range(5):
        rng=np.random.default_rng(47000+k);permuted=weights['context'].copy()
        for q,count in enumerate(counts):permuted[q,:count]=permuted[q,rng.permutation(count)]
        weights[f'shuffle_{k}']=permuted
    for name,w in weights.items():assert np.isfinite(w).all() and np.max(abs(w[~valid]),initial=0)==0;np.testing.assert_allclose(w.sum(1),1,atol=2e-6,rtol=0)
    np.savez_compressed(HERE/'predictions/weights.npz',**weights)
    files={name:sha(HERE/'predictions'/name) for name in ('spectral_logits.npy','features.npy','weights.npz')}
    result=dict(utc=utc(),status='PREDICTIONS_FROZEN_BEFORE_LABEL_JOIN',files=files,seconds=time.monotonic()-start,original_pair_max_logit_error=replay_error,
        permutation_invariance_max_errors=invariance,peak_gpu_gib=torch.cuda.max_memory_allocated()/1024**3,cpu_threads=torch.get_num_threads(),no_fitting=True,sealed_read=False)
    save(HERE/'prediction_freeze.json',result);state('READY_FOR_EVALUATION',active_process=False,pid=None,spectra_done=len(rows),spectra_total=len(rows));log('INFERENCE_COMPLETE',**result)

if __name__=='__main__':main()
