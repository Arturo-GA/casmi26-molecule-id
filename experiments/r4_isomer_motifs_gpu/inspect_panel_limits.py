"""Structural ambiguity audit only; no spectrum fitting or tuning on held-out scores."""
import os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[name]='1'
import json
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
INPUT=HERE.parent/'r3_graph_residual_gpu/upload'
panel=json.loads((INPUT/'panel.json').read_text())
with np.load(INPUT/'r3_arrays.npz') as a:
    packed=a['fp_bits'];offsets=a['offsets'];candidates=a['cand_ids'];truth=a['truth'];hard=a['hard']
count_bits=np.array([int(i).bit_count() for i in range(256)],dtype=np.int32)
report={}
for split in ('train','validation','evaluation'):
    ids=np.array([i for i,row in enumerate(panel) if row['split']==split])
    diffs=[];collisions=[];variable=[];sizes=[]
    for i in ids:
        fp=packed[candidates[offsets[i]:offsets[i+1]]]
        difference=count_bits[fp^fp[truth[i]]].sum(1)
        difference=np.delete(difference,truth[i]);diffs.append(int(difference.min()))
        collisions.append(int((difference==0).sum()))
        variable.append(int(count_bits[np.bitwise_or.reduce(fp)^np.bitwise_and.reduce(fp)].sum()))
        sizes.append(len(fp))
    for subset,mask in [('all',np.ones(len(ids),bool)),('hard',hard[ids])]:
        report[split+'/'+subset]=dict(queries=int(mask.sum()),
            closest_candidate_different_bits_quantiles=np.quantile(np.array(diffs)[mask],[0,.25,.5,.75,1]).tolist(),
            queries_with_identical_fp_decoy=int((np.array(collisions)[mask]>0).sum()),
            varying_bits_mean=float(np.array(variable)[mask].mean()),
            candidate_count_quantiles=np.quantile(np.array(sizes)[mask],[0,.25,.5,.75,1]).tolist())
report['interpretation']='Identical fingerprints cannot be distinguished by R4 neural logits; physical R1 evidence may still distinguish them. Shared held-out benchmark, not independent replication. No performance measurements used.'
(HERE/'panel_limits.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print(json.dumps(report,indent=2))
