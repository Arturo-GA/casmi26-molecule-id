"""Fixed label-free spectrum comparisons; mathematical scores, no trained weights."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[k]='1'
import numpy as np
from numba import njit,set_num_threads
set_num_threads(1)
NAMES=['sqrt_cosine','linear_cosine','peak_dice','entropy_js','neutral_loss_cosine','cosine_entropy_mean','with_precursor_cosine','sqrt_cosine_002','sqrt_cosine_010']

@njit(cache=True)
def match_scores(a,ai,b,bi,floor=.005):
    # Peptides/precursor shifts are not assumed; direct fragment masses only.
    w=[];ia=[];ib=[];left=0
    for i in range(len(a)):
        while left<len(b) and b[left]<a[i]-max(floor,5e-6*max(a[i],b[left])):left+=1
        j=left
        while j<len(b):
            tol=max(floor,5e-6*max(a[i],b[j]))
            if b[j]>a[i]+tol:break
            if abs(a[i]-b[j])<=tol:
                ia.append(i);ib.append(j);w.append(ai[i]*bi[j])
            j+=1
    useda=np.zeros(len(a),np.bool_);usedb=np.zeros(len(b),np.bool_)
    cos=0.;lin=0.;n=0;hm=0.
    order=np.argsort(np.asarray(w),kind='mergesort')[::-1]
    for pos in order:
        i=ia[pos];j=ib[pos]
        if useda[i] or usedb[j]:continue
        useda[i]=True;usedb[j]=True;n+=1
        cos+=np.sqrt(ai[i]*bi[j]);lin+=ai[i]*bi[j]
        z=(ai[i]+bi[j])/2
        hm-=z*np.log(z)
    ha=0.;hb=0.
    for i in range(len(ai)):
        ha-=ai[i]*np.log(ai[i])
        if not useda[i]:z=ai[i]/2;hm-=z*np.log(z)
    for i in range(len(bi)):
        hb-=bi[i]*np.log(bi[i])
        if not usedb[i]:z=bi[i]/2;hm-=z*np.log(z)
    entropy=max(0.,min(1.,1-(hm-(ha+hb)/2)/np.log(2.)))
    linear=lin/np.sqrt((ai*ai).sum()*(bi*bi).sum())
    return np.array([max(0.,min(1.,cos)),max(0.,min(1.,linear)),2.*n/(len(a)+len(b)),entropy])

def score_pair(a,b):
    am,ai,ar,ari,ap=a;bm,bi,br,bri,bp=b
    primary=match_scores(am,ai,bm,bi)
    nl=match_scores((ap-am)[::-1].copy(),ai[::-1].copy(),(bp-bm)[::-1].copy(),bi[::-1].copy())[0]
    raw=match_scores(ar,ari,br,bri)[0]
    strict=match_scores(am,ai,bm,bi,.002)[0];wide=match_scores(am,ai,bm,bi,.010)[0]
    return np.array([*primary,nl,.5*(primary[0]+primary[3]),raw,strict,wide],float)

def ranking_metrics(scores,positive):
    """Expected metrics under fair tie-breaking; no arbitrary candidate-ID advantage."""
    p=float(scores[positive]);neg=np.delete(scores,positive);eps=1e-12
    wins=float(np.mean((p>neg+eps)+.5*(np.abs(p-neg)<=eps)))
    higher=int((scores>p+eps).sum());tied=int((np.abs(scores-p)<=eps).sum())
    top1=1./tied if higher==0 else 0.
    rr=float(np.mean([1./rank if rank<=25 else 0. for rank in range(higher+1,higher+tied+1)]))
    return wins,top1,rr
