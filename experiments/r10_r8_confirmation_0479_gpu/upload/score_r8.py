"""Frozen R6/R8 CUDA inference; this process never opens labels.json."""
import hashlib,json,sys,time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
import r6_frozen as r6
from r8_head import Head
SEEDS=(8601,8602,8603);ARMS=('coverage','differential','scrambled')

def verify_weight(payload,name,pins):
    if (payload/name).is_file():path=payload/name
    else:
        found=list(Path('/kaggle/input').rglob(name));assert len(found)==1,(name,found);path=found[0]
    assert hashlib.sha256(path.read_bytes()).hexdigest()==pins[name],name
    return path

@torch.inference_mode()
def main():
    payload=Path(sys.argv[1]);work=Path(sys.argv[2]);path=work/'r10_features';start=time.monotonic()
    torch.set_num_threads(1);assert torch.cuda.is_available();device=torch.device('cuda:0')
    pins=json.loads((payload/'launch_manifest.json').read_text())['weights']
    with np.load(path/'arrays.npz') as x:a={k:x[k] for k in x.files}
    # Reuse only audited Data.graphs/views, with an inference-only constructor that does not require target labels.
    data=object.__new__(r6.Data);data.a=a;data.device=device
    data.fp=torch.tensor(np.unpackbits(a['fp_bits'],axis=1),device=device,dtype=torch.float16)
    data.n_mol=len(data.fp)
    with np.load(path/'physical.npz') as x:
        phase=x['phase'];structure=x['structure'];shuffle=x['shuffle']
    offsets=a['offsets'];cids=a['cand_ids'];nq=len(a['spectra']);qid=np.repeat(np.arange(nq),np.diff(offsets));n=len(qid)
    base=np.zeros((3,n),np.float32);residual=np.zeros((3,3,n),np.float32)
    for si,seed in enumerate(SEEDS):
        model=r6.Model('late').to(device)
        ck=torch.load(verify_weight(payload,f'model_late_{seed}.pt',pins),map_location='cpu',weights_only=True)
        model.load_state_dict(ck['state_dict']);model.eval();del ck
        mol=torch.zeros(data.n_mol,384,device=device)
        for start_i in range(0,data.n_mol,64):
            ids=np.arange(start_i,min(data.n_mol,start_i+64))
            with torch.autocast(device_type='cuda',dtype=torch.float16):mol[ids]=model.molecules(data.fp[ids].float(),data.graphs(ids))
        zs=[]
        for start_i in range(0,nq,16):
            ids=np.arange(start_i,min(nq,start_i+16));p,m,v=data.views(ids)
            with torch.autocast(device_type='cuda',dtype=torch.float16):z,_=model.spectrum(p,m,v)
            zs.append(F.normalize(z.float(),dim=-1))
        zs=torch.cat(zs)
        for start_i in range(0,n,4096):
            end=min(n,start_i+4096);qi=torch.tensor(qid[start_i:end],device=device);mi=torch.tensor(cids[start_i:end],device=device,dtype=torch.long)
            base[si,start_i:end]=((zs[qi]*mol[mi]).sum(-1)/.07).cpu().numpy()
        del model,mol,zs;torch.cuda.empty_cache()
        for ai,arm in enumerate(ARMS):
            head=Head().to(device);ck=torch.load(verify_weight(payload,f'model_{arm}_{seed}.pt',pins),map_location='cpu',weights_only=True)
            head.load_state_dict(ck['state_dict']);head.eval();del ck
            for start_i in range(0,n,2048):
                end=min(n,start_i+2048);ix=np.arange(start_i,end);q=qid[ix];p=phase[ix].astype(np.float32)
                if arm=='coverage':p[:,:,8:]=0
                if arm=='scrambled':p[:,:,8:]=phase[shuffle[ix],:,8:]
                b=dict(phase=torch.tensor(p,device=device),meta=torch.tensor(a['metadata'][q],device=device),valid=torch.tensor(a['view_valid'][q],device=device),structure=torch.tensor(structure[cids[ix]],device=device))
                residual[ai,si,ix]=head(b).cpu().numpy()
            del head;torch.cuda.empty_cache()
        print('R10 FROZEN SEED COMPLETE',seed,'seconds',round(time.monotonic()-start,1),flush=True)
    assert np.isfinite(base).all() and np.isfinite(residual).all() and np.abs(residual).max()<=4.00001
    np.savez_compressed(work/'r10_frozen_predictions.npz',base=base,residual=residual,offsets=offsets,cids=cids,supported=structure[:,-1]>0,query_supported=a['view_valid'].any(1))
    report=dict(status='COMPLETE',seeds=list(SEEDS),arms=list(ARMS),candidate_rows=n,queries=nq,seconds=time.monotonic()-start,peak_gpu_memory_gib=torch.cuda.max_memory_allocated()/1024**3,predictions_sha256=hashlib.sha256((work/'r10_frozen_predictions.npz').read_bytes()).hexdigest(),labels_read=False)
    (work/'r10_inference_audit.json').write_text(json.dumps(report,indent=2));print('R10 INFERENCE COMPLETE',json.dumps(report),flush=True)

if __name__=='__main__':main()
