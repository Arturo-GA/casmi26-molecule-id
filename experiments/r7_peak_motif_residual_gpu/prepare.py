"""Freeze candidate-only differential motifs and exact own R6 dependencies."""
import os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[name]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
import hashlib,json,time
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;R6=HERE.parent/'r6_multiview_transfer_gpu';UP=HERE/'upload'
START=time.monotonic()
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,v):Path(p).write_text(json.dumps(v,indent=2,allow_nan=False),encoding='utf-8')
def main():
    UP.mkdir(parents=True,exist_ok=True)
    if (UP/'r7_manifest.json').exists():raise RuntimeError('Inputs already frozen')
    molecules=json.loads((R6/'upload/molecules.json').read_text())
    panel=json.loads((R6/'upload/panel.json').read_text())
    formulas,group=np.unique([m['formula'] for m in molecules],return_inverse=True)
    with np.load(R6/'upload/arrays.npz') as a:
        fp=np.unpackbits(a['fp_bits'],axis=1);cids=a['cand_ids'];off=a['offsets'];qm=a['query_mol']
    token=np.zeros((len(molecules),64),np.int16);weight=np.zeros_like(token,dtype=np.float16)
    order=np.argsort(group,kind='stable');starts=np.r_[0,np.flatnonzero(np.diff(group[order]))+1,len(order)]
    ambiguous=0;max_mass_span=0.
    for k,(a,b) in enumerate(zip(starts[:-1],starts[1:])):
        ids=order[a:b]
        if len(ids)<=1:continue
        ambiguous+=len(ids)
        f=fp[ids].astype(np.float32);diff=f-f.mean(0);mag=np.abs(diff)
        indices=np.argsort(-mag,axis=1,kind='stable')[:,:64]
        selected=np.take_along_axis(diff,indices,axis=1)
        token[ids]=((indices+1)*np.sign(selected)).astype(np.int16)
        weight[ids]=np.abs(selected).astype(np.float16)
        max_mass_span=max(max_mass_span,float(np.ptp([molecules[i]['mass'] for i in ids])))
        if k%10000==0:print('formula groups',k,'/',len(starts)-1,flush=True)
    assert np.isfinite(weight).all() and np.all((token==0)==(weight==0))
    assert token.min()>=-2048 and token.max()<=2048
    eligible={}
    for split in sorted({r['split'] for r in panel}):
        ids=[i for i,r in enumerate(panel) if r['split']==split]
        eligible[split]=int(sum(np.sum(group[cids[off[i]:off[i+1]]]==group[qm[i]])>=2 for i in ids))
    assert eligible['train']>=10000 and eligible['evaluation']>=250,eligible
    np.savez_compressed(UP/'motifs.npz',tokens=token,weights=weight,formula_group=group.astype(np.int32))
    (UP/'r6_frozen.py').write_bytes((R6/'kernel.py').read_bytes())
    (UP/'PROTOCOL.txt').write_bytes((HERE/'PROTOCOL.txt').read_bytes())
    audits=json.loads((R6/'checkpoint_audit.json').read_text())['models']
    weights={r['filename']:r['sha256'] for r in audits if r['filename'].startswith('model_late_')}
    assert len(weights)==3
    manifest=dict(experiment='R7-PEAK-MOTIF-RESIDUAL',frozen_r6_kernel_sha256=sha(UP/'r6_frozen.py'),
        r6_input_manifest_sha256=sha(R6/'upload/input_manifest.json'),weights=weights,
        source_notebook='jarturo/casmi26-r6-multiview-transfer-long-gpu',source_notebook_version=1,
        files={n:sha(UP/n) for n in ('motifs.npz','r6_frozen.py','PROTOCOL.txt')},
        molecules=len(molecules),formula_groups=len(formulas),ambiguous_molecules=ambiguous,
        eligible_queries=eligible,max_within_formula_mass_span=max_mass_span,
        reused_test_is_exploratory=True,oracle_formula=False,elapsed_seconds=time.monotonic()-START)
    save(UP/'r7_manifest.json',manifest)
    save(UP/'dataset-metadata.json',dict(id='jarturo/casmi26-r7-peak-motif-inputs',
        title='CASMI26 R7 Peak Motif Private Inputs',licenses=[dict(name='other')]))
    save(HERE/'preparation_audit.json',manifest);print(json.dumps(manifest,indent=2),flush=True)
if __name__=='__main__':main()
