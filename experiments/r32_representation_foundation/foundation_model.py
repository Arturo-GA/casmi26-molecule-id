"""Hierarchical all-peak encoder, conditional on acquisition, with multitask heads."""
import math
import torch
from torch import nn
from torch.nn import functional as F


class SpectrumFoundation(nn.Module):
    def __init__(self, properties, width=320, block_size=128, local_layers=6, global_layers=4, dropout=.1, block_chunk=16):
        super().__init__()
        self.config=dict(properties=properties,width=width,block_size=block_size,local_layers=local_layers,global_layers=global_layers,dropout=dropout,block_chunk=block_chunk)
        self.width=width; self.block_size=block_size
        self.register_buffer('frequencies',torch.logspace(-2,2,16))
        self.adduct=nn.Embedding(11,32);self.instrument=nn.Embedding(5,16)
        self.condition=nn.Sequential(nn.Linear(54,width),nn.GELU(),nn.Linear(width,width))
        self.peak_input=nn.Sequential(nn.Linear(70,width),nn.GELU(),nn.Linear(width,width))
        local=nn.TransformerEncoderLayer(width,8,width*4,dropout,activation='gelu',batch_first=True,norm_first=True)
        global_=nn.TransformerEncoderLayer(width,8,width*4,dropout,activation='gelu',batch_first=True,norm_first=True)
        self.local=nn.TransformerEncoder(local,local_layers,norm=nn.LayerNorm(width),enable_nested_tensor=False)
        self.global_=nn.TransformerEncoder(global_,global_layers,norm=nn.LayerNorm(width),enable_nested_tensor=False)
        self.block_cls=nn.Parameter(torch.randn(1,1,width)*.02)
        self.spectrum_cls=nn.Parameter(torch.randn(1,1,width)*.02)
        self.fingerprint=nn.Sequential(nn.Linear(width,width*2),nn.GELU(),nn.Linear(width*2,4096))
        self.properties=nn.Sequential(nn.Linear(width,width),nn.GELU(),nn.Linear(width,properties))
        self.retrieval=nn.Sequential(nn.Linear(width,width),nn.GELU(),nn.Linear(width,256))
        self.mask_decoder=nn.Sequential(nn.Linear(width*2,width),nn.GELU(),nn.LayerNorm(width))
        self.mask_mass=nn.Linear(width,1500)
        self.mask_residual=nn.Linear(width,1)
        self.mask_intensity=nn.Linear(width,1)
        # TransformerEncoder clones layers; independent initialization is intentional.
        for name,module in self.named_modules():
            if isinstance(module,nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:nn.init.zeros_(module.bias)
            elif isinstance(module,nn.MultiheadAttention):
                nn.init.xavier_uniform_(module.in_proj_weight)
                if module.in_proj_bias is not None:nn.init.zeros_(module.in_proj_bias)

    def visible_features(self,b):
        mz=b['peaks'][:,:,0];it=b['peaks'][:,:,1].clamp_min(1e-12)
        hm=b['hide_mass'];hi=b['hide_intensity']
        # Mask both mass and every feature derived from that mass.
        visible_mz=torch.where(hm,torch.zeros_like(mz),mz)
        loss=b['conditions'][b['block_sample'],0,None]*1500-mz
        visible_loss=torch.where(hm,torch.zeros_like(loss),loss)
        visible_it=torch.where(hi,torch.zeros_like(it),it)
        a=visible_mz[:,:,None]*self.frequencies;c=visible_loss[:,:,None]*self.frequencies
        logit=torch.where(hi,torch.zeros_like(it),it.log().clamp_min(-25)/25)
        return torch.cat([a.sin(),a.cos(),c.sin(),c.cos(),visible_mz[:,:,None]/1500,
                          visible_loss[:,:,None]/1500,visible_it.sqrt()[:,:,None],logit[:,:,None],
                          hm.float()[:,:,None],hi.float()[:,:,None]],dim=-1)

    def forward(self,b,decode_masked=False):
        cond=self.condition(torch.cat([b['conditions'],self.adduct(b['adduct']),self.instrument(b['instrument'])],-1))
        nblocks=b['peaks'].shape[0];nqueries=len(cond)
        features=self.visible_features(b);block_cond=cond[b['block_sample']]
        local_pad=torch.cat([torch.zeros((nblocks,1),dtype=torch.bool,device=features.device),~b['peak_mask']],1)
        def encode_local(f,c,p):
            x=self.peak_input(f)+c[:,None,:]
            x=torch.cat([self.block_cls.expand(len(f),-1,-1)+c[:,None,:],x],1)
            return self.local(x,src_key_padding_mask=p)
        # Bound activation memory without dropping peaks. Checkpoint only long batches.
        if nblocks>self.config['block_chunk']:
            from torch.utils.checkpoint import checkpoint
            chunks=[]
            for lo in range(0,nblocks,self.config['block_chunk']):
                hi=lo+self.config['block_chunk'];args=(features[lo:hi],block_cond[lo:hi],local_pad[lo:hi])
                chunks.append(checkpoint(encode_local,*args,use_reentrant=False) if self.training and torch.is_grad_enabled() else encode_local(*args))
            hidden=torch.cat(chunks,0)
        else:hidden=encode_local(features,block_cond,local_pad)
        nmax=int(b['block_counts'].max().item())
        global_x=torch.zeros((nqueries,nmax+1,self.width),device=hidden.device,dtype=hidden.dtype)
        global_x[:,0]=self.spectrum_cls[0,0]+cond
        global_x[b['block_sample'],b['block_order']+1]=hidden[:,0]
        global_pad=torch.arange(nmax+1,device=hidden.device)[None,:]>b['block_counts'][:,None]
        z=self.global_(global_x,src_key_padding_mask=global_pad)
        representation=z[:,0]
        out=dict(embedding=F.normalize(self.retrieval(representation),dim=-1),
                 fingerprint_logits=self.fingerprint(representation),property_values=self.properties(representation),
                 representation=representation)
        if decode_masked:
            bi,pi=torch.where((b['hide_mass']|b['hide_intensity'])&b['peak_mask'])
            context=z[b['block_sample'][bi],b['block_order'][bi]+1]
            decoded=self.mask_decoder(torch.cat([hidden[bi,pi+1],context],-1))
            out.update(mask_positions=torch.stack([bi,pi],-1),mass_logits=self.mask_mass(decoded),
                       mass_residual=self.mask_residual(decoded).squeeze(-1),
                       log_intensity=self.mask_intensity(decoded).squeeze(-1))
        return out


def make_blocks(spectra,conditions,adduct,instrument,block_size=128,device='cpu',hidden_masks=None,layout_seed=0):
    """Canonical m/z ordering retains every peak, then pads blocks, not whole spectra."""
    import numpy as np
    blocks=[];masks=[];owners=[];orders=[];counts=[];hidden=[]
    layout_rng=np.random.default_rng(layout_seed)
    for q,x in enumerate(spectra):
        x=np.asarray(x,dtype=np.float32)
        assert x.ndim==2 and x.shape[1]==2 and len(x)>0
        assert np.isfinite(x).all() and (x[:,0]>0).all() and (x[:,1]>0).all()
        hide=np.zeros((len(x),2),bool) if hidden_masks is None else np.asarray(hidden_masks[q],bool)
        assert hide.shape==(len(x),2)
        # Hidden mass must not leak through block membership or sorting. Hidden peaks
        # form random-order blocks; layout is independent of the values to reconstruct.
        key_mass=np.where(hide[:,0],-1.,x[:,0]);key_int=np.where(hide[:,1],0.,x[:,1])
        key_int=np.where(hide[:,0],layout_rng.random(len(x)),key_int)
        order=np.lexsort((key_int,key_mass));x=x[order];hide=hide[order]
        counts.append(math.ceil(len(x)/block_size))
        for ordinal,lo in enumerate(range(0,len(x),block_size)):
            value=np.zeros((block_size,2),np.float32);mask=np.zeros(block_size,bool)
            hidden_value=np.zeros((block_size,2),bool)
            n=min(block_size,len(x)-lo);value[:n]=x[lo:lo+n];mask[:n]=True
            hidden_value[:n]=hide[lo:lo+n]
            blocks.append(value);masks.append(mask);hidden.append(hidden_value);owners.append(q);orders.append(ordinal)
    b=dict(peaks=np.stack(blocks),peak_mask=np.stack(masks),block_sample=np.array(owners,np.int64),
           block_order=np.array(orders,np.int64),block_counts=np.array(counts,np.int64),
           conditions=np.asarray(conditions,np.float32),adduct=np.asarray(adduct,np.int64),instrument=np.asarray(instrument,np.int64),
           hide_mass=np.stack(hidden)[:,:,0],hide_intensity=np.stack(hidden)[:,:,1])
    out={k:torch.as_tensor(v,device=device) for k,v in b.items()}
    return out
