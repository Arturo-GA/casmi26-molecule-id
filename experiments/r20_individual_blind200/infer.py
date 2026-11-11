"""Frozen inference only; this module never reads any answer or reference identity."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[k]='1'
import ctypes,hashlib,importlib.util,json,sys,time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];WORK=HERE/sys.argv[1];INPUT=WORK/'r10_features'
ctypes.windll.kernel32.GetCurrentProcess.restype=ctypes.c_void_p
ctypes.windll.kernel32.SetProcessAffinityMask.argtypes=[ctypes.c_void_p,ctypes.c_size_t]
assert ctypes.windll.kernel32.SetProcessAffinityMask(ctypes.windll.kernel32.GetCurrentProcess(),1)
sys.path.insert(0,str(ROOT/'experiments/r10_r8_confirmation_0479_gpu/upload'))
import r6_frozen as r6
from r8_head import Head
spec=importlib.util.spec_from_file_location('family_scoring',ROOT/'experiments/r14_public_base_families/score.py');fam=importlib.util.module_from_spec(spec);spec.loader.exec_module(fam)
PAYLOAD=ROOT/'experiments/r14_public_base_families/upload';fam.verify(PAYLOAD)
torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.cuda.set_per_process_memory_fraction(min(1.,6*1024**3/torch.cuda.get_device_properties(0).total_memory))
device=torch.device('cuda:0');start=time.monotonic();assert torch.cuda.is_available()
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def ranks(s):return 1+np.searchsorted(np.sort(-s),-s,side='left')
def fused(b,a,w):return ((1-w)/(3+ranks(b))+w/(3+ranks(a))).astype(np.float64)
@torch.inference_mode()
def encode(model,arr):
    embeddings=[]
    for start_row in range(0,len(arr['spectra']),32):
        ix=np.arange(start_row,min(start_row+32,len(arr['spectra'])));padded=np.resize(ix,32)
        pp,mm,vv=(torch.tensor(arr[k][padded],device=device) for k in ('spectra','metadata','view_valid'))
        with torch.autocast('cuda',dtype=torch.float16):z,_=model.spectrum(pp,mm,vv)
        meta=(mm*vv[:,:,None]).sum(1)/vv.sum(1)[:,None]
        embeddings.append(torch.cat([F.normalize(z.float(),dim=-1),meta],1)[:len(ix)])
    return torch.cat(embeddings)
@torch.inference_mode()
def main():
    with np.load(INPUT/'arrays.npz') as z:a={k:z[k] for k in z.files}
    with np.load(INPUT/'physical.npz') as z:phase=z['phase'];structure=z['structure']
    assert a['view_valid'].any(1).all()
    data=object.__new__(r6.Data);data.a=a;data.device=device;data.fp=torch.tensor(np.unpackbits(a['fp_bits'],axis=1),device=device,dtype=torch.float16);data.n_mol=len(data.fp)
    offsets=a['offsets'];cids=a['cand_ids'];qi=np.repeat(np.arange(len(a['spectra'])),np.diff(offsets))
    prior=read(PAYLOAD/'prior.json');p=torch.tensor(prior['prior'],device=device);groups=np.array(prior['group_ids']);scale=torch.tensor(np.sqrt([1/np.sum(groups==g) for g in groups]),device=device,dtype=torch.float32)/torch.sqrt(p*(1-p)+.02)
    weight=read(ROOT/'experiments/r13_molecular_families_local_gpu/results/calibration.json')['weights']['families'];assert weight==.05
    base_all=[];family_all=[];fused_all=[];embeddings=[];pinlog={};controls=[]
    with np.load(ROOT/'experiments/r14_public_base_families/checks/gpu/inference_arrays.npz') as z:fixture={k:z[k] for k in z.files}
    pins=read(ROOT/'experiments/r13_molecular_families_local_gpu/build_manifest.json')['pins']
    for seed in (8601,8602,8603):
        wp=ROOT/f'experiments/r6_multiview_transfer_gpu/remote_output/model_late_{seed}.pt';hp=ROOT/f'experiments/r8_physical_evidence_gpu/remote_output/model_differential_{seed}.pt'
        for path in (wp,hp):assert sha(path)==pins[str(path.relative_to(ROOT))];pinlog[str(path.relative_to(ROOT))]=sha(path)
        model=r6.Model('late').to(device);model.load_state_dict(torch.load(wp,map_location=device,weights_only=True)['state_dict']);model.eval()
        control=encode(model,fixture).cpu().numpy();expected=np.load(ROOT/f'experiments/r14_public_base_families/checks/gpu/embedding_{seed}.npy');drift=float(np.max(np.abs(control-expected)));assert drift<1e-6,drift
        controls.append(dict(seed=seed,encoder_fixture_queries=len(control),max_drift=drift))
        x=encode(model,a);embeddings.append(x.cpu().numpy())
        mol=torch.zeros(data.n_mol,384,device=device)
        for j in range(0,data.n_mol,96):
            ids=np.arange(j,min(j+96,data.n_mol));padded=np.resize(ids,96)
            with torch.autocast('cuda',dtype=torch.float16):value=model.molecules(data.fp[padded].float(),data.graphs(padded))
            mol[ids]=value[:len(ids)]
        base=((x[qi,:384]*mol[cids]).sum(-1)/.07).cpu().numpy();del mol,model;torch.cuda.empty_cache()
        head=Head().to(device);head.load_state_dict(torch.load(hp,map_location=device,weights_only=True)['state_dict']);head.eval();res=[]
        for j in range(0,len(cids),2048):
            q=qi[j:j+2048];cs=cids[j:j+2048]
            b=dict(phase=torch.tensor(phase[j:j+2048].astype(np.float32),device=device),meta=torch.tensor(a['metadata'][q],device=device),valid=torch.tensor(a['view_valid'][q],device=device),structure=torch.tensor(structure[cs],device=device))
            res.append(head(b).cpu().numpy())
        base+=np.concatenate(res);del head;torch.cuda.empty_cache()
        q=fam.probabilities(fam.load_head(PAYLOAD,'families',seed,device),x)
        c=fam.probabilities(fam.load_head(PAYLOAD,'structure',seed,device),data.fp.float())
        q=F.normalize((q-p)*scale,dim=-1);c=F.normalize((c-p)*scale,dim=-1)
        aux=(q[qi]*c[cids]).sum(-1).cpu().numpy();scores=np.zeros(len(cids),np.float64)
        for lo,hi in zip(offsets[:-1],offsets[1:]):scores[lo:hi]=fused(base[lo:hi],aux[lo:hi],weight)
        assert all(np.isfinite(t).all() for t in (base,aux,scores));base_all.append(base);family_all.append(aux);fused_all.append(scores)
        print('Frozen seed complete',seed,'seconds',round(time.monotonic()-start,1),flush=True)
    np.savez_compressed(WORK/'frozen_scores.npz',base=np.stack(base_all),families=np.stack(family_all),scores=np.stack(fused_all),offsets=offsets,cids=cids)
    report=dict(status='PASS',queries=len(a['spectra']),candidates=len(cids),seeds=3,weight=weight,primary_seed=8601,labels_read=False,trained=False,encoder_controls=controls,
        model_pins=pinlog,seconds=time.monotonic()-start,peak_gpu_gib=torch.cuda.max_memory_allocated()/1024**3,
        note='Frozen R13 design; original batch widths32/96 retained with padding; no original query labels used.')
    (WORK/'inference_audit.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k!='model_pins'}))
if __name__=='__main__':main()
