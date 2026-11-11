"""Experiment-specific code embedded into the standalone Kaggle kernel."""
class Data(BaseData):
    def training_batch(self,indices,arm):
        return super().training_batch(indices,'fingerprint')

class JointSpectrumEncoder(SpectrumEncoder):
    def __init__(self,variant):
        super().__init__();self.variant=variant

    def forward(self,peaks,metadata):
        b=peaks.shape[0];length=peaks.shape[2]+1
        p=peaks.reshape(b*2,peaks.shape[2],5);m=metadata.reshape(b*2,3)
        if self.variant=='joint_no_energy':
            m=m.clone();m[:,0]=0
        # Identical token information and parameter count for all three arms.
        condition=self.metadata(m)
        h=torch.cat([condition[:,None,:],self.peak(p)+condition[:,None,:]],dim=1)
        padding=torch.cat([torch.zeros(len(p),1,device=p.device,dtype=torch.bool),p[:,:,2]<=0],dim=1)
        for layer in self.layers[:2]:h=layer(h,src_key_padding_mask=padding)
        if self.variant=='late':
            for layer in self.layers[2:]:h=layer(h,src_key_padding_mask=padding)
            return self.norm(h[:,0]).reshape(b,2,DIM).mean(1)
        # Second half sees both acquisitions. No absolute peak/view position encoding.
        h=h.reshape(b,2*length,DIM);padding=padding.reshape(b,2*length)
        for layer in self.layers[2:]:h=layer(h,src_key_padding_mask=padding)
        return self.norm(h[:,[0,length],:]).mean(1)

class Model(BaseModel):
    def __init__(self,arm):
        super().__init__('fingerprint');self.variant=arm
        self.spectrum=JointSpectrumEncoder(arm)

def training_loss(model,data,b,scores,aux):
    loss=F.cross_entropy(scores,torch.zeros(len(scores),device=data.device,dtype=torch.long))
    return loss+.1*F.binary_cross_entropy_with_logits(aux,b['target_fp'],pos_weight=data.pos_weight)

def extra_checks(data,model,b):
    if model.variant=='joint_no_energy':
        metadata=b['meta'].clone();metadata[:,:,0]=.123
        torch.testing.assert_close(model.spectrum(b['spectra'],metadata),model.spectrum(b['spectra'],b['meta']))

def diagnostics(data):
    save('view_diagnostics.json',dict(views_per_query=2,max_peaks_per_view=96,
        energy_gap_min_ev=float((100*(data.meta[:,1,0]-data.meta[:,0,0])).abs().min()),
        same_formula_pool=True,shared_with_r3=True))

