"""R32 targeted check of the final per-query objective, no scientific evaluation."""
import os,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import numpy as np,torch
from foundation_model import SpectrumFoundation
from training_io import TrainingData
from scientific_objective import equal_query_mean,r33_loss
torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
torch.backends.cuda.enable_flash_sdp(False);torch.backends.cuda.enable_mem_efficient_sdp(False);torch.backends.cuda.enable_math_sdp(True)


def main():
    path=HERE/'checks/objective_audit.json';assert not path.exists()
    # Independent arithmetic reference: duplicating a long query's individual losses
    # does not increase its influence. Also test missing and singleton owners.
    for n in [1,3,30]:
        v=torch.tensor([1.,3.]+[7.]*n,requires_grad=True);owner=torch.tensor([0,0]+[2]*n)
        value=equal_query_mean(v,owner,4);torch.testing.assert_close(value,torch.tensor(4.5),rtol=1e-6,atol=1e-6)
        value.backward();assert abs(v.grad[:2].sum().item()-.5)<1e-6 and abs(v.grad[2:].sum().item()-.5)<1e-6
    benchmark=read(HERE/'checks/two_view_benchmark.json');assert benchmark['status']=='PASS_TWO_VIEW_BENCHMARK'
    assert benchmark['gpu_cumulative_seconds']<1700
    torch.manual_seed(32006);torch.cuda.manual_seed_all(32006)
    start=time.monotonic();torch.cuda.set_per_process_memory_fraction(6*1024**3/torch.cuda.get_device_properties(0).total_memory)
    data=TrainingData(HERE/'data');model=SpectrumFoundation(**read(HERE/'checks/preflight.json')['architecture']).cuda()
    short=int(data.fit[np.argmin(abs(data.lengths[data.fit]-80))]);long=int(data.fit[np.argmin(abs(data.lengths[data.fit]-1550))])
    rows=np.array([short,long,short,long]);batch,targets=data.batch(rows,device='cuda',masked=True,seed=32006,require_fit=True)
    model.train();out=model(batch,decode_masked=True);loss,terms=r33_loss(out,batch,targets)
    assert torch.isfinite(loss);loss.backward()
    for p in model.parameters():
        if p.grad is not None:assert torch.isfinite(p.grad).all()
    # Independent manual mean using each query separately on the same frozen logits.
    bi,pi=out['mask_positions'].unbind(-1);mass=batch['hide_mass'][bi,pi]&(batch['peaks'][bi,pi,0]<1500)
    owner=batch['block_sample'][bi][mass];target=batch['peaks'][bi,pi,0][mass].long()
    logits=out['mass_logits'][mass];reference=[]
    for q in range(len(rows)):
        if (owner==q).any():reference.append(torch.nn.functional.cross_entropy(logits[owner==q],target[owner==q]))
    torch.testing.assert_close(terms['mass_bin'],torch.stack(reference).mean(),rtol=1e-6,atol=1e-6)
    result=dict(status='PASS_OBJECTIVE_AUDIT',utc=utc(),equal_query_weight_verified=True,
        independent_querywise_cross_entropy=True,finite_gpu_gradients=True,real_queries=4,
        train_development_or_confirmation_metrics=False,gpu_session_seconds=time.monotonic()-start,
        gpu_cumulative_seconds=benchmark['gpu_cumulative_seconds']+time.monotonic()-start,
        code={name:sha(HERE/name) for name in ['scientific_objective.py','audit_objective.py']})
    save(path,result);print(json.dumps(result,indent=2))


if __name__=='__main__':main()
