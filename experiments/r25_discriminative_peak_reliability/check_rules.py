"""Leakage, symmetry and no-signal controls before real rule evaluation."""
import hashlib,json,sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
from rules import build,score,accuracy,reproduction
def spec(masses,values):
    x=np.array(values,float);return np.array(masses,float),x/x.sum()
def main():
    a1=spec([100,150,200],[.7,.2,.1]);a2=spec([100.001,150.001,200.001],[.65,.25,.1])
    b1=spec([100,150,250],[.1,.2,.7]);b2=spec([100.001,150.001,250.001],[.12,.18,.7])
    q=spec([100.002,150.002,200.002],[.68,.22,.1]);t=build([a1,a2],[b1,b2],'fixed')
    snapshot={k:v.copy() if isinstance(v,np.ndarray) else v for k,v in t.items()}
    first,cov=score(t,q)
    for method in first:assert accuracy(first[method],True)==1,method
    swapped=build([b1,b2],[a1,a2],'fixed');reverse,_=score(swapped,q)
    for k in first:np.testing.assert_allclose(first[k],-reverse[k],atol=1e-12)
    score(t,spec([1,2,3],[.9,.09,.01]))
    for k in t:
        if isinstance(t[k],np.ndarray):np.testing.assert_array_equal(snapshot[k],t[k])
        else:assert snapshot[k]==t[k]
    none=build([a1,a2],[a1,a2],'none');ns,_=score(none,q)
    assert all(accuracy(v,True)==.5 for v in ns.values()) and not none['stable'].any()
    assert t['random'].sum()==t['stable'].sum()
    # A large mean difference whose reference ranges overlap cannot be stable.
    unstable=build([a1,b1],[a2,b2],'unstable');assert not unstable['stable'].any()
    assert all(len(t[k])==len(t['centers']) for k in ('pa','pb','stable','differential','random'))
    out=dict(status='PASS_REFERENCE_ONLY_RULE_FIXTURES',checks=['correct separated prototypes','candidate swap reverses every score','queries cannot change template or masks','identical candidates tie','random control preserves selected count','overlapping ranges not stable'],rules_sha256=hashlib.sha256((HERE/'rules.py').read_bytes()).hexdigest())
    (HERE/'results/rule_checks.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
if __name__=='__main__':main()
