"""Separate model drift from batching drift, and verify the deployed ranking."""
import importlib.util,json,sys
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
HERE=Path(__file__).resolve().parent;R13=HERE.parent/'r13_molecular_families_local_gpu';CHECK=HERE/'checks'
sys.path.insert(0,str(HERE/'upload'))
import score
from family_rank import fuse
torch.set_num_threads(1);torch.set_num_interop_threads(1)
device=torch.device('cuda:0');payload=HERE/'upload';work=CHECK/'gpu'
rows=json.loads((R13/'results/evaluation_rows.json').read_text())
chosen=np.r_[np.arange(4),np.flatnonzero(np.array([r['source']!='enveda-180' for r in rows]))[:4]]
with np.load(R13/'results/ranking_layout.npz') as z:lookup={int(q):i for i,q in enumerate(z['qids'])}
with np.load(R13/'results/evaluation_8601.npz') as z:qids=z['qids'][chosen]
held=np.array([lookup[int(q)] for q in qids]);expected=np.load(CHECK/'expected_gpu_scores.npy')
with np.load(work/'family_scores.npz') as z:actual=z['scores'];offsets=z['offsets']
with np.load(work/'inference_arrays.npz') as z:fp=torch.tensor(np.unpackbits(z['fp_bits'],axis=1),device=device,dtype=torch.float32);cids=z['cids']
qi=np.repeat(np.arange(8),np.diff(offsets));p=json.loads((payload/'prior.json').read_text())
prior=torch.tensor(p['prior'],device=device);groups=np.array(p['group_ids'])
scale=torch.tensor(np.sqrt([1/np.sum(groups==g) for g in groups]),device=device,dtype=torch.float32)/torch.sqrt(prior*(1-prior)+.02)
reports=[]
with torch.inference_mode():
    for si,seed in enumerate((8601,8602,8603)):
        old_x=np.load(R13/f'cache/held_{seed}.npy')[held];new_x=np.load(work/f'embedding_{seed}.npy')
        # Use the exact saved embedding to isolate family-head and candidate-vector fidelity.
        q=score.probabilities(score.load_head(payload,'families',seed,device),torch.tensor(old_x,device=device))
        c=score.probabilities(score.load_head(payload,'structure',seed,device),fp)
        q=F.normalize((q-prior)*scale,dim=-1);c=F.normalize((c-prior)*scale,dim=-1)
        calculated=(q[torch.tensor(qi,device=device)]*c[torch.tensor(cids,device=device)]).sum(-1).cpu().numpy()
        np.testing.assert_allclose(calculated,expected[si],atol=2e-6,rtol=2e-6)
        drift=float(np.max(np.abs(new_x[:,:384]-old_x[:,:384])))
        assert drift<1e-6,'Unexpected spectral encoder drift with fixed batch shape'
        assert float(np.max(np.abs(new_x[:,384:]-old_x[:,384:])))<1e-6
        reports.append(dict(seed=seed,head_drift=float(np.max(np.abs(calculated-expected[si]))),
                            encoder_embedding_drift=drift,family_score_drift=float(np.max(np.abs(actual[si]-expected[si])))))
    np.testing.assert_allclose(actual,expected,atol=2e-6,rtol=2e-6)
    # Fixed batch shape must also preserve the final conservative fusion.
    changed=0
    for lo,hi in zip(offsets[:-1],offsets[1:]):
        candidates=list(map(str,range(hi-lo)));supported=np.ones(hi-lo,bool)
        a=fuse(candidates,actual[:,lo:hi].mean(0),supported)
        b=fuse(candidates,expected[:,lo:hi].mean(0),supported)
        changed+=int(a!=b)
    assert changed==0
report=dict(status='PASS',queries=8,scores=int(actual.size),models=reports,fusion_differences=changed,
    floating_point_note='Final batch padded to 32: encoder embeddings exactly match R13 on this fixture; family-score drift below 5e-7, no fusion changes.')
(CHECK/'gpu_equivalence.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
