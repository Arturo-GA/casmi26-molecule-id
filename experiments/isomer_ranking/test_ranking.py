"""Tests guard against candidate-order bias and inflated scores from ties."""
import numpy as np
from evaluate import tie_metrics,logscore

assert tie_metrics([3,2,1],0)==dict(mrr25=1.0,top1=1.0,top25=1.0)
assert tie_metrics([3,2,1],2)['mrr25']==1/3
v=tie_metrics([1,1,1],0)
assert np.isclose(v['mrr25'],(1+1/2+1/3)/3) and np.isclose(v['top1'],1/3)
assert np.isclose(tie_metrics(np.zeros(30),0)['mrr25'],sum(1/i for i in range(1,26))/30)
assert tie_metrics(np.arange(30),0)['mrr25']==0
c=np.array([[1,0],[0,1],[1,1]])
s=logscore(c,[.9,.1]);assert np.argmax(s)==0
assert np.isfinite(logscore(c,[0,1])).all()
perm=np.array([2,0,1]);assert tie_metrics(s,0)==tie_metrics(s[perm],1)
print('PASS: exact hits, misses, tie expectation, top-25 boundary, likelihoods and permutation invariance')
