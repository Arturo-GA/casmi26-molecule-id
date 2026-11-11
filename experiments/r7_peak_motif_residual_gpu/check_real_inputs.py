"""One-thread CPU integration check on training examples, never test metrics."""
import os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[name]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
import importlib.util,json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
torch.set_num_threads(1)
HERE=Path(__file__).resolve().parent;R6=HERE.parent/'r6_multiview_transfer_gpu'
spec=importlib.util.spec_from_file_location('r7_check',HERE/'kernel.py');r7=importlib.util.module_from_spec(spec);spec.loader.exec_module(r7)
r6=r7.load_r6(HERE/'upload');data=r6.Data(R6/'upload',torch.device('cpu'))
frozen=r6.Model('late');ck=torch.load(R6/'remote_output/model_late_8601.pt',map_location='cpu',weights_only=True)
frozen.load_state_dict(ck['state_dict']);frozen.eval()
with np.load(HERE/'upload/motifs.npz') as a:groups=a['formula_group'];tokens=a['tokens'];weights=a['weights']
ids=[];mids=[]
for i in data.splits['train']:
    lo,hi=data.offsets[i:i+2];pool=data.a['cand_ids'][lo:hi];target=data.query_mol[i]
    negatives=pool[(groups[pool]==groups[target])&(pool!=target)]
    if len(negatives)<2:continue
    ids.append(i);mids.extend([target,*negatives[:2]])
    if len(ids)==2:break
ids=np.array(ids);mids=np.array(mids);p,m,v=data.views(ids)
with torch.no_grad():
    q,context,valid=r7.encode_spectrum_tokens(frozen.spectrum,p,m,v)
    expected,_=frozen.spectrum(p,m,v);expected=F.normalize(expected.float(),dim=-1)
    torch.testing.assert_close(q,expected,atol=1e-6,rtol=1e-6)
    mol=frozen.molecules(data.fp[mids].float(),data.graphs(mids))
# Clone inference tensors outside inference mode before training the small head.
batch=dict(context=context.clone().float(),context_valid=valid.clone(),query=q.clone(),molecule=mol.clone(),
    tokens=torch.tensor(tokens[mids].astype(np.int64)),weights=torch.tensor(weights[mids].astype(np.float32)),
    inverse=torch.tensor([0,0,0,1,1,1]))
base=(batch['query'][batch['inverse']]*batch['molecule']).sum(-1).reshape(2,3)/.07
records={}
for arm in ('global','peaks'):
    r7.seed_all(8700);head=r7.Head();optimizer=torch.optim.AdamW(head.parameters(),lr=.001)
    b=dict(batch)
    if arm=='global':b['context']=batch['context'].reshape(2,4,9,384)[:,:,:1,:].expand(-1,-1,9,-1).reshape(2,36,384)
    loss=r7.objective(head,b,base,torch.ones(2,3,dtype=torch.bool));loss.backward()
    assert torch.isfinite(loss) and all(torch.isfinite(x.grad).all() for x in head.parameters() if x.grad is not None)
    optimizer.step();head.eval()
    with torch.no_grad():residual=head(b).reshape(2,3).numpy()
    assert np.isfinite(residual).all() and abs(residual).max()<=3
    records[arm]=dict(loss=float(loss.detach()),parameters=sum(p.numel() for p in head.parameters()))
assert records['global']['parameters']==records['peaks']['parameters']
report=dict(status='PASS',device='CPU',threads=1,training_query_ids=ids.tolist(),no_evaluation_labels_used=True,
    frozen_encoder_max_abs_difference=float((q-expected).abs().max()),heads=records,kernel_sha256=r7.sha(HERE/'kernel.py'))
(HERE/'real_input_preflight.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps(report,indent=2))
