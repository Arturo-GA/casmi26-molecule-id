"""Real-data CPU/CUDA equivalence plus bounded R22 tensor/checkpoint contracts."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[k]='1'
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import hashlib,json,sys,tempfile,time,importlib.util
from pathlib import Path
import numpy as np
payload=Path(sys.argv[1]).resolve();work=Path(sys.argv[2]).resolve();work.mkdir(parents=True,exist_ok=True);os.environ['R21_WORK']=str(payload/'fixture');sys.path.insert(0,str(payload/'engine'))
from gpu_features import Data,setup,score,torch
setup();start=time.monotonic();data=Data()
with np.load(payload/'fixture/checks/cpu_reference.npz') as z:ref={k:z[k] for k in z.files}
got=[];ctrl=[]
for i in range(0,len(ref['indices']),8):
    a,b=score(data,ref['indices'][i:i+8]);got.extend(a);ctrl.extend(b)
np.testing.assert_allclose(got,ref['features'],atol=2e-10,rtol=0);np.testing.assert_allclose(ctrl,ref['control'],atol=2e-10,rtol=0)
sys.path.insert(0,str(payload/'r22_code'))
from model import Ranker,features,order,rr
torch.manual_seed(22100);raw=np.zeros((6,25,12));raw[:,:4,0]=.5;raw[:,:4,1]=np.arange(4)*.2;raw[:,:4,11]=2;support=np.zeros((6,25),bool);support[:,:4]=True;support[0,1]=False
index=[dict(molecule_id=str(i),smiles=['C','CC','CCC','CCCC'],formulas=['C','C2','C3','C4'],protected=i==1) for i in range(6)];x,v=features(raw,index,support,False)
assert not x[:,:,[2,3,4,14,15,16,26,27,28]].any()
model=Ranker(x.shape[-1],'neural').cuda();t=torch.tensor(x,device='cuda');y=torch.tensor([2,0,1,3,2,1],device='cuda');base=-torch.log1p(torch.arange(1,26,device='cuda',dtype=torch.float32));opt=torch.optim.AdamW(model.parameters(),lr=.001)
assert (model(t)==0).all()
for _ in range(3):
    loss=torch.nn.functional.cross_entropy((base+model(t)).masked_fill(~torch.tensor(v,device='cuda'),-1e4),y);assert torch.isfinite(loss);opt.zero_grad();loss.backward();assert torch.isfinite(torch.nn.utils.clip_grad_norm_(model.parameters(),1.));opt.step()
model.eval()
with torch.inference_mode():expected=model(t).cpu();rev=model(t.flip(0)).cpu().flip(0)
torch.testing.assert_close(expected,rev,atol=1e-7,rtol=1e-6)
path=work/'synthetic_checkpoint.pt';torch.save(model.state_dict(),path);other=Ranker(x.shape[-1],'neural').cuda();other.load_state_dict(torch.load(path,weights_only=True));other.eval()
with torch.inference_mode():torch.testing.assert_close(other(t).cpu(),expected,atol=0,rtol=0)
assert order([0,9,8,7],support[0,:4],4)[1]==1
assert order([0,9,8,7],support[1,:4],4,True)==[0,1,2,3]
assert order([0,0,0,0],[True]*4,4)==[0,1,2,3]
spec=importlib.util.spec_from_file_location('r22_family_preflight',payload/'family/score.py');fam=importlib.util.module_from_spec(spec);spec.loader.exec_module(fam);fam.verify(payload/'family')
for kind in ('families','structure'):
    head=fam.load_head(payload/'family',kind,8601,torch.device('cuda:0'))
    with torch.inference_mode():assert torch.isfinite(fam.probabilities(head,head[1][None,:].repeat(2,1))).all()
    del head
report=dict(status='PASS',gpu=torch.cuda.get_device_name(0),cpu_gpu_pairs=len(ref['indices']),scalar_checks=int(ref['features'].size*2),max_error=float(np.abs(np.array(got)-ref['features']).max()),synthetic_gradient_steps=3,checkpoint_reload_exact=True,padding_support_protection=True,real_training_started=False,seconds=time.monotonic()-start)
report['frozen_family_heads_loaded_and_inferred']=2
(work/'pipeline_preflight.json').write_text(json.dumps(report,indent=2));print('R21-R22 PREFLIGHT',json.dumps(report),flush=True)
