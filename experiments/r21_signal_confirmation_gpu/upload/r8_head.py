import torch
from torch import nn
class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.evidence=nn.Sequential(nn.Linear(33,128),nn.GELU(),nn.Dropout(.1),nn.Linear(128,64),nn.GELU(),nn.Linear(64,1))
        self.quality=nn.Sequential(nn.Linear(11,32),nn.GELU(),nn.Linear(32,1))
    def forward(self,b):
        x=torch.cat([b['phase'],b['meta'],b['structure'][:,None,:].expand(-1,4,-1)],-1)
        score=self.evidence(x).squeeze(-1);gate=self.quality(b['meta']).squeeze(-1).masked_fill(~b['valid'],-1e4)
        weights=gate.softmax(-1);raw=(score*weights).sum(-1)
        return 4*torch.tanh(raw/4)*b['structure'][:,-1]
