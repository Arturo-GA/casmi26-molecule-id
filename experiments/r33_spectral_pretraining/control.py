"""Cheap acquisition-only control. It never reads observed peak mass/intensity."""
import torch
from torch import nn
from torch.nn import functional as F

class AcquisitionOnly(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(22,320),nn.GELU(),nn.Linear(320,320),nn.GELU(),nn.LayerNorm(320))
        self.mass=nn.Linear(320,1500);self.residual=nn.Linear(320,1);self.intensity=nn.Linear(320,1);self.embedding=nn.Linear(320,256)
    def forward(self,b,decode_masked=True):
        x=torch.cat([b['conditions'],F.one_hot(b['adduct'],11).float(),F.one_hot(b['instrument'],5).float()],-1)
        z=self.net(x);out=dict(representation=z,embedding=F.normalize(self.embedding(z),dim=-1))
        if decode_masked:
            bi,pi=torch.where((b['hide_mass']|b['hide_intensity'])&b['peak_mask']);owner=b['block_sample'][bi]
            out.update(mask_positions=torch.stack([bi,pi],-1),mass_logits=self.mass(z)[owner],
                mass_residual=self.residual(z)[owner,0],log_intensity=self.intensity(z)[owner,0])
        return out
