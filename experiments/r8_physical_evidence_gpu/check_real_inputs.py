"""GPU smoke test with real training evidence; no scientific fit or test labels."""
import os
for n in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[n]='1'
import importlib.util,json
from pathlib import Path
import numpy as np
import torch
HERE=Path(__file__).resolve().parent;R6=HERE.parent/'r6_multiview_transfer_gpu/upload'
torch.set_num_threads(1);assert torch.cuda.is_available();device=torch.device('cuda')
spec=importlib.util.spec_from_file_location('r8check',HERE/'kernel.py');r8=importlib.util.module_from_spec(spec);spec.loader.exec_module(r8)
manifest=r8.read(HERE/'upload/r8_manifest.json')
for name,h in manifest['files'].items():assert r8.sha(HERE/'upload'/name)==h
panel=r8.read(R6/'panel.json');ids=np.array([i for i,r in enumerate(panel) if r['split']=='train'][:2])
with np.load(R6/'arrays.npz') as a:
    offsets=a['offsets'];truth=a['truth'];cids=a['cand_ids'];meta=a['metadata'][ids];valid=a['view_valid'][ids]
rows=[]
for i in ids:
    lo,hi=offsets[i:i+2];positive=lo+truth[i];neg=[j for j in range(lo,hi) if j!=positive][:2]
    assert len(neg)==2;rows.extend([positive,*neg])
rows=np.array(rows)
with np.load(HERE/'upload/physical.npz') as a:
    phase=a['phase'];structure=a['structure'][cids[rows]];shuffle=a['shuffle']
    original=phase[rows].astype(np.float32);scrambled=phase[shuffle[rows],:,8:].astype(np.float32)
del phase
records={}
for arm in r8.ARMS:
    r8.seed_all(8800);model=r8.Head().to(device);opt=torch.optim.AdamW(model.parameters(),lr=.001)
    current=original.copy()
    if arm=='coverage':current[:,:,8:]=0
    if arm=='scrambled':current[:,:,8:]=scrambled
    def tensor(x):return torch.tensor(x,device=device)
    b=dict(phase=tensor(current),meta=tensor(np.repeat(meta,3,axis=0)),valid=tensor(np.repeat(valid,3,axis=0)),structure=tensor(structure))
    # Zero anchor isolates the physical head for the local numerical check only.
    loss=r8.objective(model,b,torch.zeros(2,3,device=device),torch.ones(2,3,device=device,dtype=torch.bool))
    loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step();model.eval()
    with torch.no_grad():
        scores=model(b);reverse={k:v.flip(0) for k,v in b.items()}
        torch.testing.assert_close(model(reverse),scores.flip(0),atol=1e-6,rtol=1e-6)
    assert torch.isfinite(scores).all() and scores.abs().max()<=4
    records[arm]=dict(loss=float(loss.detach()),gradient_norm=float(norm),parameters=sum(p.numel() for p in model.parameters()))
report=dict(status='PASS',device=torch.cuda.get_device_name(),threads=1,training_query_ids=ids.tolist(),heads=records,
    kernel_sha256=r8.sha(HERE/'kernel.py'),no_evaluation_labels_used=True,zero_anchor_only_for_local_numeric_check=True)
(HERE/'real_input_preflight.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps(report,indent=2))
