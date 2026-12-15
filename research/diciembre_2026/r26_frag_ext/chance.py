import sys,csv,numpy as np,statistics as st
sys.path.insert(0,'/tmp/r26'); import frag_ext as F
P='/home/user/casmi26-molecule-id/experiments/sesion_20261208/exp03/base531/results/baseline_submission.csv'
rows=list(csv.DictReader(open(P)))
rng=np.random.default_rng(0)
def hit_rate(smiles, lo=80., hi=380., n=400, kmax=2, tolppm=10., told=0.005):
    fr=F.fragments(smiles)
    if not fr: return np.nan
    masses=np.array([m for m,_ in fr])
    cand=np.concatenate([masses+F.PROTON+k*F.H for k in range(-kmax,kmax+1)])
    q=rng.uniform(lo,hi,n)
    hit=0
    for x in q:
        tol=max(x*tolppm*1e-6,told)
        if np.any(np.abs(cand-x)<=tol): hit+=1
    return hit/n
for kmax,label in [(2,'con desplazamientos H -2..+2'),(0,'sin desplazamientos H')]:
    rates=[hit_rate(c,kmax=kmax) for r in rows for c in [r['smiles'].split(';')[0]]]
    rates=[x for x in rates if x==x]
    print("%s: m/z aleatorio explicado  mediana %.3f  media %.3f  max %.3f"%(
        label,st.median(rates),st.mean(rates),max(rates)))
