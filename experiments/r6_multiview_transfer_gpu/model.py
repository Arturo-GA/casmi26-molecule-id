"""Data, molecular/spectral encoders and mass-pool inference for R6."""
import os
os.environ.setdefault('OMP_NUM_THREADS','2');os.environ.setdefault('MKL_NUM_THREADS','2');os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
import argparse,copy,hashlib,json,math,multiprocessing,queue,random,time,traceback
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
DIM=384;BATCH=32;ARMS=('late','joint','consistent');SEEDS=(8601,8602,8603)
START=time.monotonic();OUT=Path(os.environ.get('CASMI_OUTPUT','/kaggle/working'))

def log(s):print(f'[{time.monotonic()-START:.1f}s] {s}',flush=True)
def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for part in iter(lambda:f.read(8*1024*1024),b''):h.update(part)
    return h.hexdigest()
def save(name,value):
    path=OUT/name;tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False),encoding='utf-8');tmp.replace(path)
def seed_all(seed):random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
def rr(r):return np.where(r<=25,1./r,0.)
def checkpoint_save(path,value):
    path=Path(path);temporary=path.with_suffix('.tmp');torch.save(value,temporary);temporary.replace(path)

class Data:
    def __init__(self,path,device):
        self.path=Path(path);self.device=torch.device(device)
        self.manifest=json.loads((self.path/'input_manifest.json').read_text())
        assert self.manifest['experiment']=='R6-MULTIVIEW-TRANSFER'
        for name,value in self.manifest['files'].items():assert sha(self.path/name)==value,name
        self.panel=json.loads((self.path/'panel.json').read_text())
        with np.load(self.path/'arrays.npz') as a:self.a={k:a[k] for k in a.files}
        self.splits={s:np.array([i for i,r in enumerate(self.panel) if r['split']==s],np.int64) for s in sorted({r['split'] for r in self.panel})}
        self.offsets=self.a['offsets'];self.counts=np.diff(self.offsets);self.truth=self.a['truth'];self.query_mol=self.a['query_mol']
        assert self.offsets.dtype==self.truth.dtype==np.int64
        assert self.a['spectra'].dtype==np.float32 and np.isfinite(self.a['spectra']).all()
        assert np.isfinite(self.a['metadata']).all() and self.a['view_valid'].any(1).all()
        assert (self.a['view_valid'][self.splits['train']].sum(1)>=2).all()
        assert len(set(self.query_mol))==len(self.panel)
        for s in self.splits:
            if s=='train':continue
            for field in ('key','formula','scaffold'):
                assert not {r[field] for r in self.panel if r['split']=='train'}&{r[field] for r in self.panel if r['split']==s},(s,field)
        unpacked=np.unpackbits(self.a['fp_bits'],axis=1);self.n_mol=len(unpacked)
        self.fp=torch.tensor(unpacked,device=self.device,dtype=torch.float16)
        freq=unpacked[self.query_mol[self.splits['train']]].sum(0,dtype=np.float64)
        self.pos_weight=torch.tensor(np.clip((len(self.splits['train'])-freq)/(freq+1),1,20),device=self.device,dtype=torch.float32)
        del unpacked
        assert self.offsets[-1]==len(self.a['cand_ids']) and (self.truth>=-1).all() and (self.truth<self.counts).all()

    def graphs(self,ids):
        ni=[];ei=[];src=[];dst=[];members=[];base=0;no,eo=self.a['node_offsets'],self.a['edge_offsets']
        for j,i in enumerate(ids):
            na,nb=no[i:i+2];ea,eb=eo[i:i+2];n=int(nb-na)
            ni.append(np.arange(na,nb));ei.append(np.arange(ea,eb));src.append(self.a['edge_src'][ea:eb].astype(np.int64)+base)
            dst.append(self.a['edge_dst'][ea:eb].astype(np.int64)+base);members.append(np.full(n,j,np.int64));base+=n
        ni=np.concatenate(ni);ei=np.concatenate(ei)
        def t(v):return torch.tensor(v,device=self.device,dtype=torch.long)
        return dict(nodes=t(self.a['nodes'][ni]),edge=t(self.a['edge_attr'][ei]),src=t(np.concatenate(src)),dst=t(np.concatenate(dst)),member=t(np.concatenate(members)),n_graphs=len(ids))

    def views(self,ids,rng=None,single=False):
        if rng is None and not single:
            p=self.a['spectra'][ids];m=self.a['metadata'][ids];v=self.a['view_valid'][ids]
        else:
            chosen=[]
            for i in ids:
                valid=np.flatnonzero(self.a['view_valid'][i]);chosen.append(valid[:1] if single else rng.choice(valid,2,replace=False))
            chosen=np.stack(chosen);p=self.a['spectra'][ids[:,None],chosen];m=self.a['metadata'][ids[:,None],chosen];v=np.ones(chosen.shape,bool)
        return tuple(torch.tensor(x,device=self.device) for x in (p,m,v))

    def training_batch(self,ids,rng):
        mids=np.c_[self.query_mol[ids],self.a['negative_ids'][ids]];valid=mids>=0
        mids=np.where(valid,mids,self.query_mol[ids,None]);unique,inverse=np.unique(mids,return_inverse=True)
        p,m,v=self.views(ids,rng=rng)
        return dict(peaks=p,meta=m,views=v,fp=self.fp[unique].float(),graphs=self.graphs(unique),
            inverse=torch.tensor(inverse.reshape(mids.shape),device=self.device,dtype=torch.long),
            valid=torch.tensor(valid,device=self.device),target_fp=self.fp[self.query_mol[ids]].float())

class SpectrumEncoder(nn.Module):
    def __init__(self,arm):
        super().__init__();self.arm=arm
        self.register_buffer('frequencies',torch.tensor([1.,2.,4.,8.,16.,32.,64.,128.]))
        self.peak=nn.Linear(38,DIM);self.metadata=nn.Linear(11,DIM)
        self.layers=nn.ModuleList([nn.TransformerEncoderLayer(DIM,8,768,dropout=.1,activation='gelu',batch_first=True,norm_first=True) for _ in range(6)])
        self.norm=nn.LayerNorm(DIM)
    def forward(self,peaks,metadata,valid_views):
        b,v,p,_=peaks.shape;m=metadata.reshape(b*v,11);x=peaks.reshape(b*v,p,6)
        # Mass phase is computed FP32; rounding normalized m/z to half would erase fine differences.
        with torch.autocast(device_type=peaks.device.type,enabled=False):
            phase=(x.float()[:,:,[0,4]]*1000.)[:,:,:,None]*self.frequencies* (2*math.pi)
            enriched=torch.cat([x.float(),phase.sin().flatten(2),phase.cos().flatten(2)],dim=-1)
        condition=self.metadata(m);h=torch.cat([condition[:,None,:],self.peak(enriched)+condition[:,None,:]],dim=1)
        padding=torch.cat([torch.zeros(b*v,1,device=x.device,dtype=torch.bool),x[:,:,2]<=0],dim=1)
        for layer in self.layers[:3]:h=layer(h,src_key_padding_mask=padding)
        individual=self.norm(h[:,0]).reshape(b,v,DIM)
        if self.arm=='late':
            for layer in self.layers[3:]:h=layer(h,src_key_padding_mask=padding)
            z=self.norm(h[:,0]).reshape(b,v,DIM)
        else:
            h=h.reshape(b,v*(p+1),DIM);padding=padding.reshape(b,v,p+1)
            padding=padding|(~valid_views[:,:,None]);padding=padding.reshape(b,v*(p+1))
            for layer in self.layers[3:]:h=layer(h,src_key_padding_mask=padding)
            z=self.norm(h[:,torch.arange(v,device=x.device)*(p+1)])
        pooled=(z*valid_views[:,:,None]).sum(1)/valid_views.sum(1).clamp_min(1)[:,None]
        return pooled,individual

class Model(nn.Module):
    def __init__(self,arm):
        super().__init__();self.arm=arm;self.spectrum=SpectrumEncoder(arm)
        self.fp=nn.Sequential(nn.Linear(2048,1536),nn.GELU(),nn.Dropout(.1),nn.Linear(1536,DIM),nn.LayerNorm(DIM))
        self.graph=GraphEncoder();self.merge=nn.Sequential(nn.Linear(DIM*2,DIM),nn.LayerNorm(DIM));self.aux=nn.Linear(DIM,2048)
    def molecules(self,fp,graphs):return F.normalize(self.merge(torch.cat([self.fp(fp),self.graph(graphs)],dim=-1)).float(),dim=-1)
    def forward(self,b):
        raw,views=self.spectrum(b['peaks'],b['meta'],b['views']);mol=self.molecules(b['fp'],b['graphs']);z=F.normalize(raw.float(),dim=-1)
        local=(z[:,None,:]*mol[b['inverse']]).sum(-1)/.07;global_scores=z@mol[b['inverse'][:,0]].T/.07
        return dict(local=local.masked_fill(~b['valid'],-1e4),global_scores=global_scores,aux=self.aux(raw),views=F.normalize(views.float(),dim=-1))

def objective(model,data,b,out):
    zeros=torch.zeros(len(b['peaks']),device=data.device,dtype=torch.long);labels=torch.arange(len(zeros),device=data.device)
    loss=F.cross_entropy(out['local'],zeros)+.5*F.cross_entropy(out['global_scores'],labels)
    loss=loss+.1*F.binary_cross_entropy_with_logits(out['aux'],b['target_fp'],pos_weight=data.pos_weight)
    if model.arm=='consistent':
        sim=out['views'][:,0]@out['views'][:,1].T/.1
        loss=loss+.05*(F.cross_entropy(sim,labels)+F.cross_entropy(sim.T,labels))
    return loss

@torch.inference_mode()
def predict(model,data,ids,include_single=False):
    model.eval();flat=np.concatenate([np.arange(data.offsets[i],data.offsets[i+1]) for i in ids])
    unique=np.unique(data.a['cand_ids'][flat]);embedded=torch.zeros(data.n_mol,DIM,device=data.device)
    amp=data.device.type=='cuda'
    for start in range(0,len(unique),96):
        mids=unique[start:start+96]
        with torch.autocast(device_type=data.device.type,dtype=torch.float16,enabled=amp):
            embedded[mids]=model.molecules(data.fp[mids].float(),data.graphs(mids))
    result={}
    for mode in ('multi','single') if include_single else ('multi',):
        zs=[]
        for start in range(0,len(ids),BATCH):
            part=ids[start:start+BATCH];p,m,v=data.views(part,single=mode=='single')
            with torch.autocast(device_type=data.device.type,dtype=torch.float16,enabled=amp):z,_=model.spectrum(p,m,v)
            zs.append(F.normalize(z.float(),dim=-1))
        zs=torch.cat(zs);qid=np.repeat(np.arange(len(ids)),data.counts[ids]);parts=[]
        for start in range(0,len(flat),4096):
            rows=flat[start:start+4096];qi=torch.tensor(qid[start:start+4096],device=data.device,dtype=torch.long)
            mids=torch.tensor(data.a['cand_ids'][rows],device=data.device,dtype=torch.long)
            parts.append(((zs[qi]*embedded[mids]).sum(-1)/.07).cpu().numpy())
        scores=np.concatenate(parts) if parts else np.empty(0,np.float32);ranks=[];off=0
        for i in ids:
            s=scores[off:off+data.counts[i]];t=data.truth[i]
            ranks.append(1+int(np.sum(np.delete(s,t)>=s[t]-1e-6)) if t>=0 else 10**9);off+=data.counts[i]
        assert np.isfinite(scores).all();result[mode]=(np.array(ranks,np.int64),scores)
    return result
