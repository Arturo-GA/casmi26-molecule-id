import itertools, re
from collections import Counter
mass = {'C':12.0,'H':1.0078250319,'N':14.0030740052,'O':15.9949146221,'S':31.97207069,'P':30.97376151}
def parse(f):
    c=Counter()
    for el,n in re.findall(r'([A-Z][a-z]?)(\d*)', f):
        c[el]+= int(n) if n else 1
    return c
def m(c): return sum(mass[e]*n for e,n in c.items())
def fmt(c): return ''.join(f"{e}{c[e] if c[e]!=1 else ''}" for e in ['C','H','N','O','S','P'] if c[e]>0)
MH = 684.42401
bas = {'monoOH':'C24H40O3','diOH':'C24H40O4','triOH':'C24H40O5','tetraOH':'C24H40O6','oxo':'C24H38O3','oxoOH':'C24H38O4','oxodiOH':'C24H38O5','dioxo':'C24H36O4','dioxoOH':'C24H36O5','ene-OH':'C24H38O3','dienone':'C24H34O3','enone':'C24H36O3', 'chol':'C24H40O2'}
aas = {'Gly':'C2H5NO2','Ala':'C3H7NO2','Ser':'C3H7NO3','Pro':'C5H9NO2','Val':'C5H11NO2','Thr':'C4H9NO3','Cys':'C3H7NO2S','Leu':'C6H13NO2',
'Asn':'C4H8N2O3','Asp':'C4H7NO4','Gln':'C5H10N2O3','Lys':'C6H14N2O2','Glu':'C5H9NO4','Met':'C5H11NO2S','His':'C6H9N3O2','Phe':'C9H11NO2',
'Arg':'C6H14N4O2','Tyr':'C9H11NO3','Trp':'C11H12N2O2','Orn':'C5H12N2O2','Hyp':'C5H9NO3','GABA':'C4H9NO2','bAla':'C3H7NO2','Tau':'C2H7NO3S','Cit':'C6H13N3O3',
'Put':'C4H12N2','Cad':'C5H14N2','Spd':'C7H19N3','Histamine':'C5H9N3','Tyramine':'C8H11NO','Dopamine':'C8H11NO2','Serotonin':'C10H12N2O','Tryptamine':'C10H12N2','PEA':'C8H11N','Agmatine':'C5H14N4','EtA':'C2H7NO','tBu(C4H8)':'C4H10O'}
res=[]
for bn,bf in bas.items():
    for k in range(1,3):
        for combo in itertools.combinations_with_replacement(sorted(aas),k):
            c = parse(bf)+parse(aas['Glu'])
            for a in combo: c+=parse(aas[a])
            c['H'] -= 2*(k+1); c['O'] -= (k+1)
            mh = m(c)+1.00727646
            d = (mh-MH)*1000
            if abs(d)<60:
                res.append((abs(d), d, bn, 'Glu+'+'+'.join(combo), fmt(c), mh))
for r in sorted(res)[:40]:
    print(f"{r[1]:+7.1f} mDa  {r[2]:8s} {r[3]:25s} {r[4]:16s} {r[5]:.4f}")
