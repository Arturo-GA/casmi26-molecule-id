import numpy as np

def average_precision(y,scores):
    y=np.asarray(y,bool);scores=np.asarray(scores)
    if not y.any() or y.all():return None
    order=np.argsort(-scores,kind='stable');y=y[order];scores=scores[order]
    ends=np.r_[np.flatnonzero(scores[1:]!=scores[:-1]),len(scores)-1]
    tp=np.cumsum(y)[ends];delta=np.diff(np.r_[0,tp])
    return float(np.sum((delta/tp[-1])*(tp/(ends+1))))

def rank_scores(scores,true_index,tolerance=1e-6):
    true=scores[true_index];greater=int((scores>true+tolerance).sum());ties=int((abs(scores-true)<=tolerance).sum())
    assert ties>=1
    ranks=np.arange(greater+1,greater+ties+1,dtype=float)
    return np.array([np.where(ranks<=25,1/ranks,0).mean(),(ranks==1).mean(),(ranks<=3).mean(),ranks.mean()])

def bootstrap_delta(delta,groups,seed=333350,n=5000):
    delta=np.asarray(delta,float);unique,inverse,count=np.unique(groups,return_inverse=True,return_counts=True)
    if len(unique)<2:return None
    sums=np.zeros(len(unique));np.add.at(sums,inverse,delta);rng=np.random.default_rng(seed);draws=[]
    for lo in range(0,n,100):
        indexes=rng.integers(len(unique),size=(min(100,n-lo),len(unique)))
        draws.extend((sums[indexes].sum(1)/count[indexes].sum(1)).tolist())
    return np.quantile(draws,[.025,.975]).tolist()
