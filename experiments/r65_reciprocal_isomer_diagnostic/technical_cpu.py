import sys,ast
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from commond import *
from evaluated import metrics,clusters
import numpy as np,pandas as pd

for path in D.glob('*.py'):ast.parse(path.read_text(encoding='utf-8'),filename=str(path))
# Four analytic outcomes: both right, both wrong, fixed preference, exact ties.
s=np.array([[[2,1],[1,2]],[[1,2],[2,1]],[[2,1],[2,1]],[[1,1],[1,1]]],float)
m=metrics(s,s)
assert np.array_equal(m['both_correct'],[1,0,0,0])
assert np.array_equal(m['direction_accuracy'],[1,0,.5,.5])
assert np.array_equal(m['same_preference'],[0,0,1,0])
assert np.array_equal(m['any_tie'],[0,0,0,1])
p=s+np.array([3,-2])[None,None,:]
assert np.array_equal(metrics(p,s)['correction_specific_margin'],np.zeros(4))
res=np.array([[[1,0],[0,1]]]*4,float)
assert np.array_equal(metrics(s+res,s)['correction_specific_margin'],np.full(4,2.))
assert np.array_equal(metrics(s+res[:,::-1,:],s)['correction_specific_margin'],np.full(4,-2.))
ident=pd.DataFrame(dict(identity_group=list('abcdef'),connectivity_key=list('abcdef'),nonempty_scaffold=['S1','S2','S2','S3','','']))
frame=pd.DataFrame(dict(formula=['F1','F2','F3'],qa=[0,2,4],qb=[1,3,5]))
groups=clusters(frame,ident)
assert groups['F1']==groups['F2'] and groups['F3']!=groups['F1']
c.save(D/'CPU_PREFLIGHT.json',dict(status='PASS',utc=c.utc(),analytic_reciprocal_metrics=True,
       structure_prior_cancels=True,residual_swap_changes_sign=True,dependency_clusters=True,
       sources={p.name:c.sha(p) for p in [Path(__file__),D/'evaluated.py']}))
print('CPU preflight PASS: reciprocal metrics, prior cancellation, swap and dependency clusters.')
