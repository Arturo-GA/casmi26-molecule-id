"""Small candidate-ion presence learner, without an identity embedding."""
import torch
from torch import nn
class Presence(nn.Module):
    def __init__(self,input_dim,kind):
        super().__init__();self.kind=kind;self.input_dim=input_dim
        width=input_dim-1280 if kind=='descriptors' else input_dim
        self.net=nn.Linear(width,1) if kind=='linear' else nn.Sequential(nn.Linear(width,128),nn.GELU(),nn.Dropout(.1),nn.Linear(128,64),nn.GELU(),nn.Dropout(.1),nn.Linear(64,1))
    def forward(self,x):return self.net(x[:,1280:] if self.kind=='descriptors' else x).squeeze(-1)
