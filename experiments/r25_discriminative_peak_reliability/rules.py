"""Fixed reference-only rules; held-out query cannot affect the selected bins."""
import hashlib
import numpy as np

def project(mz,it,centers):
    out=np.zeros(len(centers));unmatched_sq=0.
    for mass,intensity in zip(mz,it):
        j=int(np.searchsorted(centers,mass));candidates=[x for x in (j-1,j) if 0<=x<len(centers)]
        best=min(candidates,key=lambda x:(abs(centers[x]-mass),x)) if candidates else None
        if best is not None and abs(centers[best]-mass)<=max(.005,5e-6*max(centers[best],mass)):
            out[best]+=intensity
        else:unmatched_sq+=intensity*intensity
    return out,float(unmatched_sq)

def build(references_a,references_b,seed):
    assert len(references_a)==len(references_b) and len(references_a) in (1,2)
    masses=np.sort(np.concatenate([x[0] for x in references_a+references_b]));groups=[];current=[]
    for value in masses:
        if current and value-current[0]>max(.005,5e-6*max(value,current[0])):
            groups.append(current);current=[]
        current.append(float(value))
    if current:groups.append(current)
    centers=np.array([np.mean(g) for g in groups]);a=np.stack([project(*x,centers)[0] for x in references_a]);b=np.stack([project(*x,centers)[0] for x in references_b])
    pa=a.mean(0);pb=b.mean(0);effect=np.abs(pa-pb)>=.01
    stable=effect&((a.min(0)>b.max(0))|(b.min(0)>a.max(0)))
    k=int((stable if len(a)==2 else effect).sum())
    rng=np.random.default_rng(int(hashlib.sha256(str(seed).encode()).hexdigest()[:16],16))
    random=np.zeros(len(centers),bool);random[rng.permutation(len(centers))[:k]]=True
    return dict(centers=centers,a=a,b=b,pa=pa,pb=pb,differential=effect,stable=stable,random=random,nrefs=len(a))

def score(template,query):
    q,unmatched=project(*query,template['centers']);a=template['pa'];b=template['pb'];total=float(np.sum(query[1]));qnorm=np.sqrt((q*q).sum()+unmatched)
    def cosine(p,power):
        if power==.5:return float(np.sqrt(p*q).sum()/np.sqrt(p.sum()*total))
        return float(np.dot(p,q)/(np.linalg.norm(p)*qnorm))
    d=np.abs(q-b)-np.abs(q-a)
    values={'sqrt_cosine':cosine(a,.5)-cosine(b,.5),'linear_cosine':cosine(a,1)-cosine(b,1),
            'l1_all':float(d.sum()),'exclusive_intensity':float(q[(a>0)&(b==0)].sum()-q[(b>0)&(a==0)].sum()),
            'l1_differential':float(d[template['differential']].sum()),'random_equal_k':float(d[template['random']].sum())}
    if template['nrefs']==2:values['l1_stable']=float(d[template['stable']].sum())
    return values,float(q.sum())

def accuracy(margin,truth_a):
    if abs(margin)<=1e-12:return .5
    return float((margin>0)==bool(truth_a))

def reproduction(template,query_a,query_b):
    a=template['pa'];b=template['pb'];qa=project(*query_a,template['centers'])[0];qb=project(*query_b,template['centers'])[0]
    out=[]
    for threshold in (.001,.01,.05):
        ma=(a>=threshold)&(b==0);mb=(b>=threshold)&(a==0);count=int(ma.sum()+mb.sum())
        retained=int(((qa>0)&ma).sum()+((qb>0)&mb).sum())
        preserved=int(((qa>0)&(qb==0)&ma).sum()+((qb>0)&(qa==0)&mb).sum())
        out.append(dict(kind='exclusive_presence',threshold=threshold,bins=count,retained=retained,reproduced=preserved))
    for threshold in (.01,.05):
        mask=np.abs(a-b)>=threshold;count=int(mask.sum());sign=((a-b)*(qa-qb)>0)&mask
        out.append(dict(kind='intensity_direction',threshold=threshold,bins=count,retained=int(sign.sum()),reproduced=int((sign&(np.abs(qa-qb)>=threshold)).sum())))
    return out
