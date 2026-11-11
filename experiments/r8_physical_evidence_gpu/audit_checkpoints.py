"""Verify the nine downloaded heads reproduce saved residuals on a fixed subset."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
os.environ['CUDA_VISIBLE_DEVICES']='-1';os.environ['PYTHONDONTWRITEBYTECODE']='1'
import hashlib,importlib.util,json
from pathlib import Path
import numpy as np
import torch
HERE=Path(__file__).resolve().parent;OUT=HERE/'remote_output';R6=HERE.parent/'r6_multiview_transfer_gpu/upload'
torch.set_num_threads(1)
spec=importlib.util.spec_from_file_location('r8_saved',HERE/'model.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
read=lambda p:json.loads(p.read_text(encoding='utf-8'))
panel=read(R6/'panel.json');ids=np.array([i for i,r in enumerate(panel) if r['split'] not in ('train','validation')])
selected=np.concatenate([np.flatnonzero(np.array([panel[i]['source'] for i in ids])==s)[:3] for s in ('enveda-180','gnps','massbank','riken')])
with np.load(R6/'arrays.npz') as a:
    off=a['offsets'];cids=a['cand_ids'];meta=a['metadata'];valid=a['view_valid']
with np.load(HERE/'upload/physical.npz') as a:structure=a['structure'];shuffle=a['shuffle']
phase=np.load(HERE/'cache/phase.npy',mmap_mode='r')
flat=np.concatenate([np.arange(off[ids[i]],off[ids[i]+1]) for i in selected])
qids=np.repeat(ids[selected],np.diff(off)[ids[selected]])
eval_offsets=np.r_[0,np.cumsum(np.diff(off)[ids])]
eval_flat=np.concatenate([np.arange(eval_offsets[i],eval_offsets[i+1]) for i in selected])
result=[];kernel_sha=hashlib.sha256((HERE/'kernel.py').read_bytes()).hexdigest()
for arm in ('coverage','differential','scrambled'):
    x=phase[flat].astype(np.float16).astype(np.float32)
    if arm=='coverage':x[:,:,8:]=0
    if arm=='scrambled':x[:,:,8:]=phase[shuffle[flat],:,8:].astype(np.float16).astype(np.float32)
    batch=dict(phase=torch.tensor(x),meta=torch.tensor(meta[qids]),valid=torch.tensor(valid[qids]),structure=torch.tensor(structure[cids[flat]]))
    for seed in (8601,8602,8603):
        path=OUT/f'model_{arm}_{seed}.pt';ck=torch.load(path,map_location='cpu',weights_only=True)
        selection=read(OUT/f'selection_{arm}_{seed}.json')
        assert ck['kernel_sha256']==kernel_sha and ck['epoch']==selection['best_epoch'] and ck['arm']==arm and ck['seed']==seed
        model=mod.Head().eval();model.load_state_dict(ck['state_dict'])
        assert all(torch.isfinite(v).all() for v in model.state_dict().values())
        with torch.inference_mode():pred=model(batch).numpy()
        with np.load(OUT/f'evaluation_{arm}_{seed}.npz') as a:expected=a['residual'][eval_flat]
        np.testing.assert_allclose(pred,expected,atol=1e-5,rtol=1e-5)
        result.append(dict(file=path.name,epoch=ck['epoch'],max_abs_residual_error=float(abs(pred-expected).max()),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
report=dict(status='PASS',device='cpu',threads=1,queries=len(selected),candidate_rows_per_model=len(flat),models=result)
(HERE/'checkpoint_audit.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps(report,indent=2))
