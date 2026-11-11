"""Identical global/local compatibility heads plus a linear calibration control."""
import math,torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

class Compatibility(nn.Module):
    def __init__(self,width=128):
        super().__init__();self.width=width
        self.candidate=nn.Sequential(nn.Linear(4096,width),nn.GELU(),nn.LayerNorm(width))
        self.global_projection=nn.Sequential(nn.Linear(320,width),nn.LayerNorm(width))
        self.query=nn.Linear(width*2,width,bias=False)
        self.key=nn.Linear(320,width,bias=False);self.value=nn.Linear(320,width)
        self.score=nn.Sequential(nn.Linear(width*5,width),nn.GELU(),nn.LayerNorm(width),nn.Linear(width,1))
        nn.init.zeros_(self.score[-1].weight);nn.init.zeros_(self.score[-1].bias)
    def forward(self,fingerprints,global_mean,contexts,logits,base_scores):
        f=self.candidate(fingerprints);g=self.global_projection(global_mean)[:,None,:].expand_as(f)
        q=self.query(torch.cat([f,g],-1));lengths=torch.tensor([len(x) for x in contexts],device=f.device)
        context=pad_sequence(contexts,batch_first=True);key=self.key(context);value=self.value(context)
        mask=torch.arange(context.shape[1],device=f.device)[None,:]<lengths[:,None]
        attn=(q@key.transpose(-1,-2)/math.sqrt(self.width)).masked_fill(~mask[:,None,:],-torch.inf).softmax(-1)
        z=attn@value;raw=self.score(torch.cat([f,g,f*g,z,f*z],-1)).squeeze(-1)
        residual=2*torch.tanh(raw/2)
        return base_scores+10*residual.double(),residual

class LinearCalibration(nn.Module):
    def __init__(self):
        super().__init__();self.gain=nn.Parameter(torch.zeros(4096));self.bias=nn.Parameter(torch.zeros(4096))
    def forward(self,fingerprints,global_mean,contexts,logits,base_scores):
        raw=torch.einsum('bd,bkd->bk',logits*self.gain+self.bias,fingerprints)/10
        residual=2*torch.tanh(raw/2)
        return base_scores+10*residual.double(),residual
