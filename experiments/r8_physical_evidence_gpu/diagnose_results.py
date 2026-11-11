"""Post-hoc formula diagnosis. Never used for model/epoch selection."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[key]='1'
import json
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;R6=HERE.parent/'r6_multiview_transfer_gpu/upload';OUT=HERE/'remote_output'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def rr(r):return np.where(r<=25,1./r,0.)
panel=read(R6/'panel.json');molecules=read(R6/'molecules.json')
formula=np.array([r['formula'] for r in molecules])
ids=np.array([i for i,r in enumerate(panel) if r['split'] not in ('train','validation')])
with np.load(R6/'arrays.npz') as a:
    input_offsets=a['offsets'];input_cids=a['cand_ids']
    counts=np.diff(input_offsets)[ids];truth=a['truth'][ids]
    cids=np.concatenate([input_cids[input_offsets[i]:input_offsets[i+1]] for i in ids])
offsets=np.r_[0,counts.cumsum()];candidate_formula=formula[cids]
by_arm={arm:dict(top1=[],formula=[],within_formula_rank=[]) for arm in ('frozen','coverage','differential','scrambled')}
for seed in (8601,8602,8603):
    for arm in by_arm:
        with np.load(OUT/f'evaluation_{"coverage" if arm=="frozen" else arm}_{seed}.npz') as a:
            scores=a['base_scores' if arm=='frozen' else 'scores'];ranks=a['baseline_ranks' if arm=='frozen' else 'ranks']
        same=[];restricted=[]
        for i,t in enumerate(truth):
            lo,hi=offsets[i:i+2];f=candidate_formula[lo:hi];s=scores[lo:hi]
            same.append(f[s.argmax()]==f[t]);restricted.append(int(((s>=s[t]-1e-6)&(f==f[t])).sum()))
        by_arm[arm]['top1'].append(ranks==1)
        by_arm[arm]['formula'].append(same)
        by_arm[arm]['within_formula_rank'].append(restricted)
by_arm={a:{k:np.array(v) for k,v in d.items()} for a,d in by_arm.items()}
source=np.array([panel[i]['source'] for i in ids]);masks=dict(enveda=source=='enveda-180',ood=source!='enveda-180')
result=dict(posthoc=True,formula_oracle_only_for_error_diagnosis=True,panels={})
for name,mask in masks.items():
    result['panels'][name]=dict(n=int(mask.sum()),arms={},transitions={})
    for arm,d in by_arm.items():
        result['panels'][name]['arms'][arm]=dict(top1=float(d['top1'][:,mask].mean()),
            winning_formula_accuracy=float(d['formula'][:,mask].mean()),
            diagnostic_within_true_formula_mrr25=float(rr(d['within_formula_rank'][:,mask]).mean()))
    for base in ('frozen','coverage'):
        fixed=by_arm['differential']['top1']&~by_arm[base]['top1']
        wrong_formula=~by_arm[base]['formula']
        result['panels'][name]['transitions']['differential_vs_'+base]=dict(
            fixed_top1_per_seed=fixed[:,mask].sum(1).tolist(),
            fixed_with_initial_wrong_formula_per_seed=(fixed&wrong_formula)[:,mask].sum(1).tolist(),
            fixed_with_initial_correct_formula_per_seed=(fixed&~wrong_formula)[:,mask].sum(1).tolist())
(HERE/'diagnostics.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result,indent=2))
