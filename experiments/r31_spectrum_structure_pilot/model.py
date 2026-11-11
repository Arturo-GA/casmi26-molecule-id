"""Full-peak set encoder and candidate graph compatibility; no public weights."""
import math
import torch
from torch import nn
from torch.nn import functional as F


class Spectrum(nn.Module):
    def __init__(self,d=64):
        super().__init__();self.register_buffer('frequencies',torch.logspace(-2,2,16))
        self.peaks=nn.Sequential(nn.Linear(72,d),nn.GELU(),nn.Linear(d,d),nn.LayerNorm(d))
        self.latents=nn.Parameter(torch.randn(12,d)*.1)
        self.key=nn.Linear(d,d,bias=False);self.value=nn.Linear(d,d)
        self.final=nn.Sequential(nn.Linear(d*2,d*2),nn.GELU(),nn.LayerNorm(d*2))
    def forward(self,x,mask):
        mz=x[:,:,0];it=x[:,:,1].clamp_min(1e-10);loss=x[:,:,3]-mz
        a=mz[:,:,None]*self.frequencies;b=loss[:,:,None]*self.frequencies
        e=F.one_hot((x[:,:,2]/20-1).long().clamp(0,2),3).float()
        features=torch.cat([a.sin(),a.cos(),b.sin(),b.cos(),mz[:,:,None]/1000,loss[:,:,None]/1000,
            it.sqrt()[:,:,None],it.log().clamp_min(-20)[:,:,None]/20,x[:,:,3:4]/1000,e],dim=-1)
        t=self.peaks(features);attention=torch.einsum('ld,bnd->bln',self.latents,self.key(t))/8
        attention=attention.masked_fill(~mask[:,None,:],-1e4).softmax(-1)
        z=attention@self.value(t)
        return z,self.final(torch.cat([z.mean(1),z.amax(1)],-1))


class Graph(nn.Module):
    def __init__(self,d=64):
        super().__init__();self.element=nn.Embedding(119,24,padding_idx=0)
        self.input=nn.Linear(33,d)
        self.messages=nn.ModuleList([nn.ModuleList([nn.Linear(d,d,bias=False) for _ in range(4)]) for _ in range(3)])
        self.own=nn.ModuleList([nn.Linear(d,d) for _ in range(3)])
        self.norm=nn.ModuleList([nn.LayerNorm(d) for _ in range(3)])
    def forward(self,numbers,atoms,bonds,mask):
        x=F.gelu(self.input(torch.cat([self.element(numbers.long()),atoms],-1)))
        adjacency=[(bonds==b).to(x.dtype) for b in range(1,5)]
        degree=(bonds>0).sum(-1).clamp_min(1).to(x.dtype)[:,:,None]
        for messages,own,norm in zip(self.messages,self.own,self.norm):
            neighbor=sum(torch.bmm(a,m(x)) for a,m in zip(adjacency,messages))/degree
            x=F.gelu(norm(own(x)+neighbor))*mask[:,:,None]
        return x


class Compatibility(nn.Module):
    def __init__(self,kind):
        super().__init__();self.kind=kind
        if kind=='linear':
            self.fp_head=nn.Linear(6144,1024)
        else:
            self.spectrum=Spectrum();self.fp_head=nn.Linear(128,1024)
            if kind=='descriptors':self.molecule=nn.Sequential(nn.Linear(24,128),nn.GELU(),nn.Linear(128,64))
            else:self.molecule=Graph()
            self.q=nn.Linear(64,64,bias=False);self.k=nn.Linear(64,64,bias=False)
            self.local=nn.Sequential(nn.Linear(192,64),nn.GELU(),nn.LayerNorm(64))
            self.score=nn.Sequential(nn.Linear(384,128),nn.GELU(),nn.Linear(128,1))
    def forward(self,b):
        valid=b['valid'];B,K=valid.shape
        if self.kind=='linear':
            fp=self.fp_head(b['hist']);p=fp.sigmoid();f=b['fingerprints']
            score=torch.einsum('bd,bkd->bk',p,f)/(p.square().sum(-1).sqrt()[:,None]*f.square().sum(-1).sqrt().clamp_min(1))/.1
        else:
            latent,global_spec=self.spectrum(b['spectra'],b['peak_mask']);fp=self.fp_head(global_spec)
            if self.kind=='descriptors':
                x=self.molecule(b['descriptors']).reshape(B*K,1,64);mask=valid.reshape(B*K,1)
            else:
                mask=b['atom_mask'].reshape(B*K,60)
                x=self.molecule(b['numbers'].reshape(B*K,60),b['atoms'].reshape(B*K,60,9),b['bonds'].reshape(B*K,60,60),mask)
            z=latent[:,None,:,:].expand(B,K,-1,-1).reshape(B*K,12,64)
            cross=(self.q(x)@self.k(z).transpose(-1,-2)/8).softmax(-1)@z
            local=self.local(torch.cat([x,cross,x*cross],-1))
            def pool(t):
                mean=(t*mask[:,:,None]).sum(1)/mask.sum(1).clamp_min(1)[:,None]
                maximum=t.masked_fill(~mask[:,:,None],-1e4).amax(1)
                maximum=torch.where(mask.any(1)[:,None],maximum,torch.zeros_like(maximum))
                return torch.cat([mean,maximum],-1).reshape(B,K,128)
            summary=torch.cat([pool(x),pool(local),global_spec[:,None,:].expand(-1,K,-1)],-1)
            score=self.score(summary).squeeze(-1)
        return score.masked_fill(~valid,-1e4),fp
