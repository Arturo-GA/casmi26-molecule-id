"""Fresh symmetric spectrum-pair relation model; no structure inputs."""
import math
import torch
from torch import nn

WIDTH=64;PEAKS=96;ACQUISITION_DIM=15

class PeakEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('periods',torch.tensor([.02,.1,1.,4.,16.,64.,256.,1024.]))
        self.input=nn.Sequential(nn.Linear(36,WIDTH),nn.GELU(),nn.LayerNorm(WIDTH))
        layer=nn.TransformerEncoderLayer(WIDTH,4,128,dropout=0.,activation='gelu',batch_first=True,norm_first=True)
        self.encoder=nn.TransformerEncoder(layer,2,enable_nested_tensor=False)
    def forward(self,mz,intensity,mask,precursor):
        m=mz.float();loss=precursor.float()[:,None]-m
        angle_m=m[:,:,None]*(2*math.pi/self.periods)
        angle_l=loss[:,:,None]*(2*math.pi/self.periods)
        values=torch.cat((angle_m.sin(),angle_m.cos(),angle_l.sin(),angle_l.cos(),
                          (m/1500)[:,:,None],(loss/1500)[:,:,None],intensity.sqrt()[:,:,None],
                          (torch.log(intensity.clamp_min(1e-12))/30)[:,:,None]),dim=-1)
        safe=mask.clone();safe[:,0]|=~safe.any(dim=1)
        h=self.encoder(self.input(values),src_key_padding_mask=~safe)*mask[:,:,None]
        weights=intensity*mask;weights=weights/weights.sum(dim=1,keepdim=True).clamp_min(1e-12)
        mean=(h*weights[:,:,None]).sum(dim=1)
        maximum=h.masked_fill(~mask[:,:,None],-1e4).amax(dim=1)
        maximum=torch.where(mask.any(dim=1)[:,None],maximum,torch.zeros_like(maximum))
        return h,torch.cat((mean,maximum),dim=-1)

class RelationModel(nn.Module):
    def __init__(self,arm='FULL'):
        super().__init__();self.arm=arm;self.peak_encoder=PeakEncoder()
        self.register_buffer('delta_periods',torch.tensor([.01,.1,1.,10.,100.]))
        self.register_buffer('mass_periods',torch.tensor([50.,250.,1000.]))
        self.head=nn.Sequential(nn.Linear(421+ACQUISITION_DIM,128),nn.GELU(),nn.Linear(128,64),nn.GELU(),nn.Linear(64,1))
    def metadata(self,pq,pr,acq):
        a,b=pq.float(),pr.float();mean=(a+b)/2;delta=(a-b).abs()
        raw=torch.stack((mean/1000,delta/500,torch.minimum(a,b)/1000,torch.maximum(a,b)/1000,delta/mean.clamp_min(1)),dim=-1)
        d=delta[:,None]*(2*math.pi/self.delta_periods);m=mean[:,None]*(2*math.pi/self.mass_periods)
        return torch.cat((raw,d.sin(),d.cos(),m.sin(),m.cos(),acq.float()),dim=-1)
    def interactions(self,mq,iq,kq,hq,mr,ir,kr,hr,pq,pr):
        difference=mq[:,:,None]-mr[:,None,:]
        tolerance=torch.maximum(torch.full_like(difference,.01),torch.maximum(mq[:,:,None],mr[:,None,:])*1e-5)
        shift=pq-pr;valid=kq[:,:,None]&kr[:,None,:]
        similarity=torch.bmm(hq,hr.transpose(1,2))/math.sqrt(WIDTH)
        base=torch.sqrt(iq[:,:,None]*ir[:,None,:])
        outputs=[]
        for residual in (difference,difference-shift[:,None,None]):
            edge=valid&(residual.abs()<=tolerance);weight=base*edge;total=weight.sum((1,2))
            mean=(similarity*weight).sum((1,2))/total.clamp_min(1e-12)
            variance=((similarity-mean[:,None,None]).square()*weight).sum((1,2))/total.clamp_min(1e-12)
            maximum=similarity.masked_fill(~edge,-1e4).amax((1,2));maximum=torch.where(total>0,maximum,torch.zeros_like(maximum))
            qmass=(iq*edge.any(2)).sum(1);rmass=(ir*edge.any(1)).sum(1)
            edge_fraction=edge.sum((1,2))/(kq.sum(1)*kr.sum(1)).clamp_min(1)
            covered=(edge.any(2).sum(1)/kq.sum(1).clamp_min(1)+edge.any(1).sum(1)/kr.sum(1).clamp_min(1))/2
            outputs.append(torch.stack((total,edge_fraction,mean,variance,maximum,(qmass+rmass)/2,(qmass-rmass).abs(),covered),dim=1))
        return torch.cat(outputs,dim=1)
    def pair_from_encoded(self,mq,iq,kq,hq,gq,mr,ir,kr,hr,gr,pq,pr,acq):
        meta=self.metadata(pq,pr,acq)
        if self.arm=='MASS_ACQUISITION':
            spectral=torch.zeros((len(pq),400),device=meta.device,dtype=meta.dtype)
        else:
            global_features=torch.cat((gq+gr,(gq-gr).abs(),gq*gr),dim=1)
            interaction=self.interactions(mq,iq,kq,hq,mr,ir,kr,hr,pq,pr)
            spectral=torch.cat((global_features,interaction),dim=1)
        return self.head(torch.cat((spectral,meta),dim=1)).squeeze(-1)
    def forward(self,mq,iq,kq,mr,ir,kr,pq,pr,acq):
        if self.arm=='MASS_ACQUISITION':
            meta=self.metadata(pq,pr,acq)
            return self.head(torch.cat((torch.zeros((len(pq),400),device=meta.device),meta),dim=1)).squeeze(-1)
        hq,gq=self.peak_encoder(mq,iq,kq,pq);hr,gr=self.peak_encoder(mr,ir,kr,pr)
        return self.pair_from_encoded(mq,iq,kq,hq,gq,mr,ir,kr,hr,gr,pq,pr,acq)
