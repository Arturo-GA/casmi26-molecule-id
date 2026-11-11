"""Frozen R13 primary (R6 late + R8 differential + family0.05), no query labels."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[k]='1'
import csv,hashlib,importlib.util,json,sys,time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
import r6_frozen as r6
from r8_head import Head
from score_r8 import verify_weight
def read(p):return json.loads(p.read_text())
def rank(s):return 1+np.searchsorted(np.sort(-s),-s,side='left')
@torch.inference_mode()
def main():
    payload=Path(sys.argv[1]);work=Path(sys.argv[2]);start=time.monotonic();torch.set_num_threads(1);torch.set_num_interop_threads(1);assert torch.cuda.is_available();device=torch.device('cuda:0');torch.cuda.set_per_process_memory_fraction(min(1.,6*1024**3/torch.cuda.get_device_properties(0).total_memory))
    family=payload/'family';spec=importlib.util.spec_from_file_location('family',family/'score.py');fam=importlib.util.module_from_spec(spec);spec.loader.exec_module(fam);fam.verify(family)
    with np.load(work/'r10_features/arrays.npz') as z:a={k:z[k] for k in z.files}
    with np.load(work/'r10_features/physical.npz') as z:phase=z['phase'];structure=z['structure']
    pin=read(payload/'launch_manifest.json')['weights'];data=object.__new__(r6.Data);data.a=a;data.device=device;data.fp=torch.tensor(np.unpackbits(a['fp_bits'],axis=1),device=device,dtype=torch.float16);data.n_mol=len(data.fp)
    model=r6.Model('late').to(device);model.load_state_dict(torch.load(verify_weight(payload,'model_late_8601.pt',pin),map_location=device,weights_only=True)['state_dict']);model.eval();emb=[]
    for j in range(0,len(a['spectra']),32):
        ids=np.arange(j,min(j+32,len(a['spectra'])));pad=np.resize(ids,32);p,m,v=(torch.tensor(a[k][pad],device=device) for k in ('spectra','metadata','view_valid'))
        with torch.autocast('cuda',dtype=torch.float16):z,_=model.spectrum(p,m,v)
        meta=(m*v[:,:,None]).sum(1)/v.sum(1)[:,None];emb.append(torch.cat([F.normalize(z.float(),dim=-1),meta],1)[:len(ids)])
    emb=torch.cat(emb);mol=torch.zeros(data.n_mol,384,device=device)
    for j in range(0,data.n_mol,96):
        ids=np.arange(j,min(j+96,data.n_mol));pad=np.resize(ids,96)
        with torch.autocast('cuda',dtype=torch.float16):v=model.molecules(data.fp[pad].float(),data.graphs(pad))
        mol[ids]=v[:len(ids)]
    cids=a['cand_ids'];qid=np.repeat(np.arange(len(emb)),np.diff(a['offsets']));base=((emb[qid,:384]*mol[cids]).sum(-1)/.07).cpu().numpy();del mol,model;torch.cuda.empty_cache()
    head=Head().to(device);head.load_state_dict(torch.load(verify_weight(payload,'model_differential_8601.pt',pin),map_location=device,weights_only=True)['state_dict']);head.eval();res=[]
    for j in range(0,len(cids),2048):
        q=qid[j:j+2048];cs=cids[j:j+2048];b=dict(phase=torch.tensor(phase[j:j+2048].astype(np.float32),device=device),meta=torch.tensor(a['metadata'][q],device=device),valid=torch.tensor(a['view_valid'][q],device=device),structure=torch.tensor(structure[cs],device=device));res.extend(head(b).cpu().numpy())
    base+=np.asarray(res);del head;torch.cuda.empty_cache()
    prior=read(family/'prior.json');pr=torch.tensor(prior['prior'],device=device);groups=np.array(prior['group_ids']);scale=torch.tensor(np.sqrt([1/np.sum(groups==g) for g in groups]),device=device,dtype=torch.float32)/torch.sqrt(pr*(1-pr)+.02)
    q=fam.probabilities(fam.load_head(family,'families',8601,device),emb);c=fam.probabilities(fam.load_head(family,'structure',8601,device),data.fp.float());q=F.normalize((q-pr)*scale,dim=-1);c=F.normalize((c-pr)*scale,dim=-1);aux=(q[qid]*c[cids]).sum(-1).cpu().numpy()
    mols=read(work/'r10_features/molecules.json');panel=read(work/'r10_features/panel.json');allpools=read(payload/'r22/pretrain_pools.json');out={mid:[] for mid in allpools};scores=np.zeros(len(cids))
    for i,rr in enumerate(panel):
        lo,hi=a['offsets'][i:i+2];ss=[mols[c]['smiles'] for c in cids[lo:hi]];s=.95/(3+rank(base[lo:hi]))+.05/(3+rank(aux[lo:hi]));scores[lo:hi]=s
        order=sorted(range(len(ss)),key=lambda j:(-s[j],hashlib.sha256(('R22-base-tie:'+rr['molecule_id']+':'+ss[j]).encode()).hexdigest()));out[rr['molecule_id']]=[ss[j] for j in order[:25]]
    assert np.isfinite(scores).all()
    with (work/'pretrain_baseline.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.writer(f);w.writerow(['molecule_id','smiles']);w.writerows((mid,';'.join(ss)) for mid,ss in out.items())
    np.savez_compressed(work/'frozen_r13_scores.npz',base=base,aux=aux,scores=scores,cids=cids,offsets=a['offsets'])
    report=dict(status='PASS',labels_read=False,trained=False,seed=8601,queries=len(out),nonempty_queries=len(panel),candidate_pairs=len(cids),seconds=time.monotonic()-start,peak_gpu_gib=torch.cuda.max_memory_allocated()/1024**3)
    (work/'frozen_r13_audit.json').write_text(json.dumps(report,indent=2));print('R22 FROZEN BASE',json.dumps(report),flush=True)
if __name__=='__main__':main()
