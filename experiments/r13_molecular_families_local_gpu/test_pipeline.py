"""Exercise calibration, zero-weight controls, held-out metrics and saved-rank audit."""
import importlib.util,json
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
def load(name,path):
    s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
m=load('r13_fixture',HERE/'kernel.py');r11=load('r11_fixture',HERE.parent/'r11_physical_controls_local_gpu/kernel.py')
fixture=HERE/'fixture';m.ROOT=fixture;m.OUT=fixture/'results';m.OUT.mkdir(parents=True,exist_ok=True)
p=fixture/'r6_multiview_transfer_gpu/upload';p.mkdir(parents=True,exist_ok=True)
n=1004;truth=np.ones(n,np.int64);np.savez(p/'arrays.npz',truth=truth)
rows=[dict(split='validation' if i<1000 else 'evaluation',source='enveda-180' if i%2 else 'gnps',n_views=2,key=str(i),formula=str(i),scaffold=str(i)) for i in range(n)]
offsets=np.arange(n+1)*3;qids=np.arange(n)
for seed in m.SEEDS:
    for arm in m.HEADS:
        (m.OUT/f'model_{arm}_{seed}.pt').write_bytes(b'fixture: hash only; never deserialized')
        (m.OUT/f'selection_{arm}_{seed}.json').write_text(json.dumps(dict(name=arm,seed=seed,fixture=True)),encoding='utf-8')
    np.savez_compressed(m.OUT/f'scores_{seed}.npz',base=np.tile([3.,2.,1.],n).astype(np.float32),families=np.tile([0.,3.,2.],n).astype(np.float32),
        metadata=np.tile([3.,2.,1.],n).astype(np.float32),fingerprint=np.tile([3.,2.,1.],n).astype(np.float32),permuted=np.tile([3.,2.,1.],n).astype(np.float32),family_confidence=np.ones(n)*.8)
m.fusion_preflight();m.calibrate(rows,qids,offsets,r11);cal=m.read(m.OUT/'calibration.json')
assert cal['weights']==dict(families=.5,metadata=0.,fingerprint=0.,permuted=0.)
m.evaluate(rows,qids,offsets,r11);a=m.read(m.OUT/'metrics.json')
assert abs(a['primary']['delta_mrr25']-.5)<1e-10 and a['audit']['independently_recomputed_ranks']==60
assert a['panels']['ood']['arms']['families']['mrr25']==1. and a['panels']['ood']['arms']['baseline']['mrr25']==.5
(HERE/'pipeline_preflight.json').write_text(json.dumps(dict(status='PASS',queries=n,independent_rank_checks=60,known_delta=.5,calibration_selects_known_weight=True,zero_weight_controls=True)),encoding='utf-8')
print('PIPELINE FIXTURE PASS; known gain, selection, zero-weight controls and60ranks')
