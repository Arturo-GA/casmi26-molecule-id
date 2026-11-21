"""One candidate admission, one explicit eviction and an optional abstention."""
import numpy as np


def removable(keys):
    """A vacancy or another appearance of the same metric identity has no coverage cost."""
    if len(keys)<25:
        return [len(keys)]
    redundant=[i for i,k in enumerate(keys) if i and (k is None or k in keys[:i])]
    return redundant or list(range(10,len(keys)))


def apply_action(keys,new,action):
    if action is None:return list(keys)
    k,j=action
    assert new and new not in keys and 1<=k<=j<=len(keys) and len(keys)<=25
    return list(keys[:k])+[new]+list(keys[k:j])+list(keys[j+1:])


def adaptive(keys,new,prob,valid,cap,penalty):
    n=len(keys)
    if n==0 or not new or new in keys or len(prob)!=n+1 or not valid[-1] or cap<0:
        return None
    p=np.asarray(prob,dtype=float).copy()
    for j,key in enumerate(keys):
        if key is None or key in keys[:j]:p[j]=0.
    p/=max(1.,p.sum())
    new_p=p[-1]
    if new_p<=0:return None
    rank=np.arange(1,n+1,dtype=float)
    shift=np.r_[0.,np.cumsum(p[:n]/(rank*(rank+1)))]
    best_score=0.
    best=None
    for j in removable(keys):
        p_evict=p[j] if j<n else 0.
        if (j<n and not valid[j] and keys[j] is not None and keys[j] not in keys[:j]) or p_evict>cap:continue
        k=np.arange(1,j+1)
        if not len(k):continue
        harm=p_evict/(j+1)+shift[j]-shift[k]
        utility=new_p/(k+1)-penalty*harm
        pos=int(np.argmax(utility))
        if utility[pos]>best_score:
            best_score=float(utility[pos])
            best=(int(k[pos]),int(j))
    return best


def simple(keys,scores,direct=False):
    if not keys:return None
    choices=removable(keys)
    if choices==[len(keys)]:j=len(keys)
    else:
        tail=[j for j in choices if j>=len(keys)-10]
        if not tail:tail=choices
        j=min(tail,key=lambda i:(float(np.mean(scores[i])),-i))
    return (j if direct else 1,j)
