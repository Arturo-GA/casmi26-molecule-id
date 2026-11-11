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
Mobs = 684.42401 - 1.00727646
acids = {}
# fatty acids C10..C26 with 0..6 double bonds, plus hydroxy (+O)
for n in range(10,27):
    for d in range(0,7):
        for ox in range(0,3):
            acids[f"FA{n}:{d}" + (f"+{ox}O" if ox else "")] = f"C{n}H{2*n-2*d}O{2+ox}"
bas = {'BA-monoOH':'C24H40O3','BA-diOH':'C24H40O4','BA-triOH':'C24H40O5','BA-tetraOH':'C24H40O6','BA-oxo':'C24H38O3','BA-oxoOH':'C24H38O4','BA-oxodiOH':'C24H38O5','BA-dioxo':'C24H36O4','BA-dioxoOH':'C24H36O5','BA-trioxo':'C24H34O5'}
acids.update(bas)
aas = {'Gly':'C2H5NO2','Ala':'C3H7NO2','Ser':'C3H7NO3','Pro':'C5H9NO2','Val':'C5H11NO2','Thr':'C4H9NO3','Cys':'C3H7NO2S','Leu':'C6H13NO2',
'Asn':'C4H8N2O3','Asp':'C4H7NO4','Gln':'C5H10N2O3','Lys':'C6H14N2O2','Glu':'C5H9NO4','Met':'C5H11NO2S','His':'C6H9N3O2','Phe':'C9H11NO2',
'Arg':'C6H14N4O2','Tyr':'C9H11NO3','Trp':'C11H12N2O2','Orn':'C5H12N2O2','Hyp':'C5H9NO3','GABA':'C4H9NO2','bAla':'C3H7NO2','Tau':'C2H7NO3S','Cit':'C6H13N3O3'}
res=[]
for an,af in acids.items():
    for k in range(0,3):
        for combo in itertools.combinations_with_replacement(sorted(aas),k):
            c = parse(af)+parse(aas['Glu'])
            for a in combo: c+=parse(aas[a])
            c['H'] -= 2*(k+1); c['O'] -= (k+1)
            ppm=(m(c)-Mobs)/Mobs*1e6
            if abs(ppm)<15:
                res.append((abs(ppm),ppm,an,'Glu+'+'+'.join(combo),fmt(c)))
for r in sorted(res)[:50]:
    print(f"{r[1]:+7.2f} ppm  {r[2]:14s} {r[3]:25s} {r[4]}")
