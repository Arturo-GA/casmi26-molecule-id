"""Functional checks without source spectra, labels, or fitted weights."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
import time
import torch
from model import RelationModel
from common import HERE,SEED,save,sha

def run(device='cpu'):
    torch.set_num_threads(1);torch.manual_seed(SEED);started=time.monotonic()
    b=3;n=96
    mq=torch.linspace(50,600,n,dtype=torch.float64,device=device).repeat(b,1)
    mr=mq+torch.tensor([0.,.007,7.],device=device)[:,None]
    iq=torch.rand(b,n,device=device);iq/=iq.sum(1,keepdim=True)
    ir=torch.rand(b,n,device=device);ir/=ir.sum(1,keepdim=True)
    kq=torch.ones(b,n,dtype=torch.bool,device=device);kr=kq.clone();kq[2]=False;kr[2]=False
    pq=torch.tensor([650.,650.,700.],dtype=torch.float64,device=device);pr=pq+7
    acq=torch.zeros(b,15,device=device);acq[:,0]=.3;acq[:,8]=1
    outputs={}
    for arm in ('FULL','MASS_ACQUISITION','ASSOCIATION_CONTROL'):
        torch.manual_seed(SEED);model=RelationModel(arm).to(device).eval()
        y=model(mq,iq,kq,mr,ir,kr,pq,pr,acq)
        swap=model(mr,ir,kr,mq,iq,kq,pr,pq,acq)
        assert y.shape==(b,) and torch.isfinite(y).all()
        assert torch.allclose(y,swap,atol=2e-5,rtol=2e-5)
        y.square().mean().backward()
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        if arm=='MASS_ACQUISITION':
            changed=model(mq+111,ir,kq,mr-17,iq,kr,pq,pr,acq)
            assert torch.equal(y.detach(),changed.detach())
        outputs[arm]={'swap_max_abs':float((y-swap).abs().max().detach()),'finite_empty_spectrum':True,'finite_backward':True}
    return {'status':'PASS','device':device,'source_data_read':False,'weights_loaded':False,'wall_seconds':time.monotonic()-started,'arms':outputs,'model_sha256':sha(HERE/'model.py')}

if __name__=='__main__':
    result=run();save(HERE/'SYNTHETIC_CHECKS.json',result);print(result['status'])
