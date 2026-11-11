"""Post-hoc uncertainty sensitivity and saved-score verification; no model fitting."""
import os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[name]='1'
import json, sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'r1_energy_isomers'))
from run import cluster_interval, reciprocal

def main():
    out={}
    for experiment,splits in [('r1_energy_isomers',['evaluation','riken_transfer','np_diagnostic']),
                             ('r1b_energy_confirmation',['confirmation','riken_confirmation'])]:
        folder=HERE.parent/experiment
        run=folder/(folder/'LATEST_RESULT.txt').read_text().strip()
        panel=json.loads((folder/'cache/panel.json').read_text())
        queries=json.loads((run/'per_query.json').read_text())
        metrics=json.loads((run/'metrics.json').read_text())
        with np.load(run/'scores.npz') as arr:
            for arm in ('ordered','unordered'):
                for i,row in enumerate(queries):
                    s=arr[arm][arr['offsets'][i]:arr['offsets'][i+1]]
                    t=arr['truth'][i]
                    independent_rank=1+sum(v>=s[t]-1e-10 for j,v in enumerate(s) if j!=t)
                    assert independent_rank==row['ranks'][arm]
        for split in splits:
            rows=[r for r in queries if r['split']==split]
            delta=reciprocal(np.array([r['ranks']['ordered'] for r in rows]))-reciprocal(np.array([r['ranks']['unordered'] for r in rows]))
            assert abs(delta.mean()-metrics['panels'][split]['comparisons']['ordered_minus_unordered']['delta_mrr25'])<1e-12
            # Union queries sharing formula OR scaffold, protecting both dependencies.
            parent=list(range(len(rows))); seen={}
            def root(i):
                while parent[i]!=i:
                    parent[i]=parent[parent[i]]; i=parent[i]
                return i
            for i,row in enumerate(rows):
                for field in ('formula','scaffold'):
                    key=(field,row[field])
                    if key in seen: parent[root(i)]=root(seen[key])
                    else: seen[key]=i
            groups=[str(root(i)) for i in range(len(rows))]
            sensitivity=cluster_interval(delta,groups,seed=20261030)
            sensitivity['n_dependency_groups']=sensitivity.pop('n_scaffolds')
            details=[r for r in panel if r['split']==split]
            out[experiment+'/'+split]=dict(
                posthoc_formula_or_scaffold_sensitivity=sensitivity,
                candidate_count_mean=float(np.mean([len(r['candidates']) for r in details])),
                instruments=sorted({r['instrument'] for r in details}),
                gained_top1=sum(r['ranks']['ordered']==1 and r['ranks']['unordered']>1 for r in rows),
                lost_top1=sum(r['ranks']['unordered']==1 and r['ranks']['ordered']>1 for r in rows))
    target=HERE/'AUDIT.json'
    target.write_text(json.dumps(dict(saved_score_recomputation='PASS',
        posthoc=True,does_not_replace_preregistered_primary=True,panels=out),indent=2),encoding='utf-8')
    print(json.dumps(out,indent=2))

if __name__=='__main__': main()
