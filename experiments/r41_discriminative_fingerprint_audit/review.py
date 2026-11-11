import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import json,hashlib
from pathlib import Path
import numpy as np,pandas as pd
H=Path(__file__).resolve().parent;R=H.parents[1]
def read(p):return json.loads(p.read_text(encoding='utf8'))
own=pd.read_parquet(H/'own_per_query.parquet');ext=pd.read_parquet(H/'external_per_query.parquet')
with np.load(R/'experiments/r38_metadata_robustness/evaluation/per_query.npz') as z:
    ref=np.array(z['primary'][0])
a=own[own.arm=='R34'].sort_values('query')
np.testing.assert_allclose(a[['mrr25','top1','recall25']].to_numpy(),ref[:,[0,1,3]],atol=1e-10,rtol=0)
with np.load(R/'experiments/r39_condition_dropout/evaluation/development_metrics.npz') as z:
    ref=np.array(z['primary'][4])
b=own[own.arm=='R39'].sort_values('query')
np.testing.assert_allclose(b[['mrr25','top1','recall25']].to_numpy(),ref[:,[0,1,3]],atol=1e-10,rtol=0)
assert (own.loc[~own.present,['mrr25','top1','recall25']]==0).all().all()
assert len(a)==len(b)==4096 and own.key.nunique()==4096
assert len(ext)==1024 and ext.key.nunique()==512
diagnostics={}
for name,frame in [('own',own),('external',ext[ext.split=='confirmation'])]:
    for arm in ('R34','R39'):
        d=frame[(frame.arm==arm)&frame.present&frame.isomer_rival_present].copy()
        d['fp_count_delta']=d.nearest_positive_bits-d.nearest_negative_bits
        bins={}
        for k,mask in [('true_fewer_bits',d.fp_count_delta<0),('equal_bits',d.fp_count_delta==0),('true_more_bits',d.fp_count_delta>0)]:
            s=d[mask];bins[k]=dict(n=len(s),pair_win=float(s.nearest_win.mean()) if len(s) else None)
        diagnostics[name+'_'+arm]=bins
report=dict(status='PASS_REPRODUCED_CACHED_OWN_METRICS',own_rank_metrics_replayed=8192,
    external_definition_differs_from_R37_solo='R41 permits unsupported slots to move and uses expected ties; R37 freezes unsupported slots. Do not compare the raw aggregate MRR as a new variant.',
    fingerprint_count_diagnostic=diagnostics,
    distinction='Near-50% thresholded discriminative-bit accuracy is also sensitive to calibration; it alone does not prove absence of spectral information.',
    next='Matched targeted-bit loss with random-bit and unchanged-loss controls, evaluated on same pools. No score-fusion weight search.')
(H/'COMPLETED_REVIEW.json').write_text(json.dumps(report,indent=2),encoding='utf8')
print(json.dumps(report,indent=2))
