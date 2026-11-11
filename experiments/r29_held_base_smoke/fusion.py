"""Fixed structural-formula slot-preserving fusion. No query identity features."""
import numpy as np

def fuse(candidates,formulas,scores,supported):
    assert len(candidates)==len(formulas)==len(scores)==len(supported)
    assert len(set(candidates))==len(candidates)
    result=list(candidates)
    for formula in sorted({f for f in formulas if f is not None}):
        positions=[i for i,f in enumerate(formulas) if f==formula]
        if len(positions)<2 or not all(supported[i] and np.isfinite(scores[i]) for i in positions):continue
        ordered=sorted(positions,key=lambda i:(-scores[i],i));newrank={i:r+1 for r,i in enumerate(ordered)}
        # Exact learned-score ties keep baseline rank in the secondary ordering.
        value={i:.70/(3+r+1)+.30/(3+newrank[i]) for r,i in enumerate(positions)}
        merged=sorted(positions,key=lambda i:(-value[i],i))
        for slot,source in zip(positions,merged):result[slot]=candidates[source]
    assert sorted(result)==sorted(candidates);return result

def checks():
    assert fuse(['a','b','c'],['F','G','F'],[.1,.9,.8],[True]*3)==['a','b','c']
    # With only two candidates and these fixed weights, rank1 is deliberately protected.
    names=list('abcdefgh');f=['F']*8;s=list(range(8))
    out=fuse(names,f,s,[True]*8);assert out!=names and sorted(out)==names
    assert fuse(names,f,s,[False]+[True]*7)==names
    assert fuse(names,f,[1.]*8,[True]*8)==names
    assert fuse(names,list('ABCDEFGH'),s,[True]*8)==names
    return dict(ties=True,slots=True,abstention=True,no_candidate_insertion=True)
