"""Bounded CUDA and checkpoint compatibility check before expensive public inference."""
import hashlib,json,os,subprocess,sys,time
from pathlib import Path
payload=Path(sys.argv[1]);start=time.monotonic()
subprocess.run([sys.executable,str(payload/'rdkit_bootstrap.py')],check=True,timeout=300)
import numpy as np
import torch
from torch.nn import functional as F
from rdkit import Chem,rdBase
from rdkit.Chem import rdFingerprintGenerator
import r6_frozen as r6
from r8_head import Head
from pack_helpers import graph
from pack_inference import pack_views
from score_r8 import verify_weight
from evaluate import fuse
import pandas as pd
torch.set_num_threads(1);assert torch.cuda.is_available();assert rdBase.rdkitVersion=='2026.03.3'
device=torch.device('cuda:0');pins=json.loads((payload/'launch_manifest.json').read_text())
smiles=['CC(=O)Oc1ccccc1C(=O)O','CC(C)Cc1ccc(C(C)C(=O)O)cc1','Cn1c(=O)c2c(ncn2C)n(C)c1=O','CC(=O)Nc1ccc(O)cc1']
gen=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048)
nd=[];ss=[];dd=[];ee=[];no=[0];eo=[0]
for s in smiles:
    a,b,c,d=graph(s);nd.append(a);ss.append(b);dd.append(c);ee.append(d);no.append(no[-1]+len(a));eo.append(eo[-1]+len(b))
data=object.__new__(r6.Data);data.device=device
data.a=dict(nodes=np.concatenate(nd),edge_src=np.concatenate(ss),edge_dst=np.concatenate(dd),edge_attr=np.concatenate(ee),node_offsets=np.array(no),edge_offsets=np.array(eo))
fp=torch.tensor(np.stack([gen.GetFingerprintAsNumPy(Chem.MolFromSmiles(s)) for s in smiles]),device=device,dtype=torch.float32)
records=[]
for i in range(4):
    records.append(dict(molecule_id=str(i),spectrum_id=str(i),ms2_mzs=[43.,65.,80.,100.,120.,140.],ms2_normalized_intensities=[.1,.4,1.,.8,.2,.3],base_peak_intensity=100.,adduct='[M+H]+',precursor_mz=200.,collision_energy_ev=[20.,40.],collision_energy_orig_units='eV'))
sp,mt,valid,view_audit=pack_views(pd.DataFrame(records),list(map(str,range(4))))
assert sp.shape==(4,4,128,6) and valid.sum()==4 and np.all(mt[:,0,2]==.3) and np.all(mt[:,0,4]==1.)
px=torch.tensor(sp,device=device);mx=torch.tensor(mt,device=device);vx=torch.tensor(valid,device=device);timings=[]
with torch.inference_mode():
    for seed in (8601,8602,8603):
        model=r6.Model('late').to(device);ck=torch.load(verify_weight(payload,f'model_late_{seed}.pt',pins['weights']),map_location='cpu',weights_only=True)
        model.load_state_dict(ck['state_dict']);model.eval();del ck
        torch.cuda.synchronize();t=time.monotonic()
        with torch.autocast(device_type='cuda',dtype=torch.float16):
            z,_=model.spectrum(px,mx,vx);mol=model.molecules(fp,data.graphs(np.arange(4)))
        score=F.normalize(z.float(),dim=-1)@mol.T/.07;torch.cuda.synchronize();timings.append(time.monotonic()-t)
        assert torch.isfinite(score).all();del model;torch.cuda.empty_cache()
        for arm in ('coverage','differential','scrambled'):
            head=Head().to(device);ck=torch.load(verify_weight(payload,f'model_{arm}_{seed}.pt',pins['weights']),map_location='cpu',weights_only=True)
            head.load_state_dict(ck['state_dict']);head.eval();del ck
            b=dict(phase=torch.zeros(4,4,16,device=device),meta=mx,valid=vx,structure=torch.ones(4,6,device=device))
            r=head(b);assert torch.isfinite(r).all() and r.abs().max()<=4
            changed={k:(v.flip(1) if k!='structure' else v) for k,v in b.items()};torch.testing.assert_close(head(changed),r,atol=1e-6,rtol=1e-6)
            b['structure'][:,-1]=0;assert (head(b)==0).all();del head
assert fuse(['a','b','c'],[0,10,20],[True,True,True],0)==['a','b','c']
assert fuse(['a','b','c'],[0,10,20],[True,True,True],.5,True)==['a','b','c']
assert fuse(['a','b','c'],[0,10,20],[True,False,True],.5)[1]=='b'
result=dict(status='PASS',gpu=torch.cuda.get_device_name(),rdkit=rdBase.rdkitVersion,checkpoints_verified=12,
    synthetic_r6_inference_seconds=timings,views_mask_and_permutation=True,unsupported_zero_residual=True,protected_and_zero_weight_identity=True,
    peak_gpu_memory_gib=torch.cuda.max_memory_allocated()/1024**3,elapsed_seconds=time.monotonic()-start)
Path('/kaggle/working/r10_preflight.json').write_text(json.dumps(result,indent=2));print('R10 CUDA PREFLIGHT',json.dumps(result),flush=True)
