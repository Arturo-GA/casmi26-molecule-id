"""Identical linear readers for frozen representations; no backbone updates."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

class LinearReader(nn.Module):
    def __init__(self,mean,std,stats):
        super().__init__()
        self.register_buffer('mean',torch.tensor(mean,dtype=torch.float32))
        self.register_buffer('std',torch.tensor(std,dtype=torch.float32))
        frequency=torch.tensor(stats['fp_frequency'],dtype=torch.float32)
        self.register_buffer('prior_logit',torch.logit(frequency))
        self.register_buffer('positive_weight',torch.tensor(stats['positive_weight'],dtype=torch.float32))
        self.register_buffer('fp_active',torch.tensor(stats['fp_active'],dtype=torch.bool))
        self.register_buffer('property_active',torch.tensor(stats['property_active'],dtype=torch.bool))
        self.fingerprint=nn.Linear(320,4096);self.properties=nn.Linear(320,len(stats['property_mean']))
        nn.init.zeros_(self.fingerprint.weight);nn.init.zeros_(self.properties.weight);nn.init.zeros_(self.properties.bias)
        with torch.no_grad():self.fingerprint.bias.copy_(self.prior_logit+self.positive_weight.log())

    def forward(self,features):
        x=(features-self.mean)/self.std
        weighted=self.fingerprint(x)
        weighted=torch.where(self.fp_active[None,:],weighted,self.prior_logit+self.positive_weight.log())
        props=self.properties(x)
        props=torch.where(self.property_active[None,:],props,torch.zeros_like(props))
        return weighted,weighted-self.positive_weight.log(),props

    def loss(self,features,fp,properties):
        weighted,logits,pred=self(features)
        a=F.binary_cross_entropy_with_logits(weighted[:,self.fp_active],fp[:,self.fp_active],pos_weight=self.positive_weight[self.fp_active])
        b=F.smooth_l1_loss(pred[:,self.property_active],properties[:,self.property_active])
        return a+b,{'weighted_fp_bce':a,'property_huber':b}

@torch.no_grad()
def selection_metrics(model,x,fp,props,batch=512):
    totals=np.zeros(3);model.eval()
    for lo in range(0,len(x),batch):
        hi=min(len(x),lo+batch);_,logits,pred=model(x[lo:hi])
        a=F.binary_cross_entropy_with_logits(logits,fp[lo:hi]);b=F.smooth_l1_loss(pred[:,model.property_active],props[lo:hi,model.property_active])
        c=((logits.sigmoid()-fp[lo:hi])**2).mean()
        totals+=(hi-lo)*np.array([float(a),float(b),float(c)])
    model.train();totals/=len(x)
    return dict(fp_bce=float(totals[0]),property_huber=float(totals[1]),fp_brier=float(totals[2]))
