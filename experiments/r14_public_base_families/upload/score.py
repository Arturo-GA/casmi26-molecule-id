"""Frozen R6 spectral encoder + R13 family heads. No fitting or label access."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[key]='1'
import argparse, hashlib, importlib.util, json, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

class Classifier(nn.Module):
    def __init__(self,d,c):
        super().__init__()
        self.net=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,256),nn.GELU(),nn.Dropout(.1),
                               nn.Linear(256,128),nn.GELU(),nn.Linear(128,c))
    def forward(self,x):return self.net(x)

def sha(path):
    with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def verify(payload):
    manifest=json.loads((payload/'manifest.json').read_text())
    for name,value in manifest['files'].items():assert sha(payload/name)==value,name
    return manifest

def load_head(payload,name,seed,device):
    ck=torch.load(payload/f'model_{name}_{seed}.pt',map_location=device,weights_only=True)
    assert ck['kernel_sha256']=='9a173d865c3aa47153febfdc5182b87fa8a48ee201958f1234f41f8e8f3e8289'
    model=Classifier(ck['input_dim'],ck['output_dim']).to(device)
    model.load_state_dict(ck['state_dict']);model.eval()
    return model,ck['mean'],ck['std']

@torch.inference_mode()
def probabilities(head,x):
    model,mean,std=head
    return torch.cat([model((x[i:i+1024].float()-mean)/std).sigmoid() for i in range(0,len(x),1024)])

@torch.inference_mode()
def run(payload,work,weights):
    start=time.monotonic(); manifest=verify(payload)
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    if os.name=='nt':
        import ctypes
        ctypes.windll.kernel32.GetCurrentProcess.restype=ctypes.c_void_p
        ctypes.windll.kernel32.SetProcessAffinityMask.argtypes=[ctypes.c_void_p,ctypes.c_size_t]
        assert ctypes.windll.kernel32.SetProcessAffinityMask(ctypes.windll.kernel32.GetCurrentProcess(),1)
    assert torch.cuda.is_available(),'CUDA required; refuse silent CPU fallback'
    device=torch.device('cuda:0');torch.cuda.set_device(device)
    torch.cuda.set_per_process_memory_fraction(min(1.,6*1024**3/torch.cuda.get_device_properties(0).total_memory),0)
    spec=importlib.util.spec_from_file_location('r14_frozen_r6',payload/'r6_frozen.py')
    r6=importlib.util.module_from_spec(spec);spec.loader.exec_module(r6)
    with np.load(work/'inference_arrays.npz') as z:a={k:z[k] for k in z.files}
    valid=a['view_valid'];good=valid.any(1);qids=np.flatnonzero(good)
    cid=a['cids'];qi=np.repeat(np.arange(len(valid)),np.diff(a['offsets']))
    p=json.loads((payload/'prior.json').read_text());prior=torch.tensor(p['prior'],device=device)
    groups=np.asarray(p['group_ids']);gw=np.array([1/np.sum(groups==g) for g in groups],np.float32)
    scale=torch.tensor(np.sqrt(gw),device=device)/torch.sqrt(prior*(1-prior)+.02)
    fp=torch.tensor(np.unpackbits(a['fp_bits'],axis=1),device=device,dtype=torch.float32)
    seed_scores=[]
    for seed in (8601,8602,8603):
        name=f'model_late_{seed}.pt'; paths=list(weights.rglob(name))
        matches=[path for path in paths if sha(path)==manifest['r6_weights'][name]]
        assert matches,'Missing pinned R6 weight '+name
        model=r6.Model('late').to(device)
        ck=torch.load(matches[0],map_location=device,weights_only=True)
        model.load_state_dict(ck['state_dict']);model.eval();del ck
        embedding=np.zeros((len(valid),395),np.float32)
        for start_row in range(0,len(qids),32):
            ix=qids[start_row:start_row+32]
            # Match the training/evaluation inference batch shape, including the final batch.
            # Repeated padding rows never enter the output or interact across queries.
            padded=np.resize(ix,32)
            pp,mm,vv=(torch.tensor(a[k][padded],device=device) for k in ('spectra','metadata','view_valid'))
            with torch.autocast(device_type='cuda',dtype=torch.float16):z,_=model.spectrum(pp,mm,vv)
            meta=(mm*vv[:,:,None]).sum(1)/vv.sum(1)[:,None]
            embedding[ix]=torch.cat([F.normalize(z.float(),dim=-1),meta],1)[:len(ix)].cpu().numpy()
        del model;torch.cuda.empty_cache()
        np.save(work/f'embedding_{seed}.npy',embedding)
        q=probabilities(load_head(payload,'families',seed,device),torch.tensor(embedding,device=device))
        c=probabilities(load_head(payload,'structure',seed,device),fp)
        q=F.normalize((q-prior)*scale,dim=-1);c=F.normalize((c-prior)*scale,dim=-1)
        scores=np.empty(len(cid),np.float32)
        for i in range(0,len(cid),1024):
            scores[i:i+1024]=(q[torch.tensor(qi[i:i+1024],device=device)]*c[torch.tensor(cid[i:i+1024],device=device)]).sum(-1).cpu().numpy()
        assert np.isfinite(scores).all()
        seed_scores.append(scores)
        print('R14 FAMILIES SEED',seed,'seconds',round(time.monotonic()-start,1),flush=True)
    np.savez_compressed(work/'family_scores.npz',scores=np.stack(seed_scores),offsets=a['offsets'],
                        supported=a['supported'][cid],query_supported=good)
    report=dict(status='PASS',seconds=time.monotonic()-start,gpu=torch.cuda.get_device_name(0),
                peak_gpu_gib=torch.cuda.max_memory_allocated()/1024**3,seeds=3,queries=len(valid),
                trained=False,labels_read=False,aggregation='mean raw family cosine over three frozen seeds')
    (work/'family_inference_audit.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print('R14 INFERENCE',json.dumps(report),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--payload',required=True);p.add_argument('--work',required=True);p.add_argument('--weights',required=True)
    a=p.parse_args();run(Path(a.payload),Path(a.work),Path(a.weights))
