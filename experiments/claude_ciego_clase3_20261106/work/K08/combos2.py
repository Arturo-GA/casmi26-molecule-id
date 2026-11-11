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
oxo = {'3oxo':'C24H38O3','3oxo-OH':'C24H38O4','3oxo-diOH':'C24H38O5','3,7dioxo':'C24H36O4','3oxo-ene':'C24H36O3','3,7dioxo-12OH':'C24H36O5'}
ba = {'monoOH':'C24H40O3','diOH':'C24H40O4','triOH':'C24H40O5','oxoOH':'C24H38O4','oxodiOH':'C24H38O5','tetraOH':'C24H40O6','ene-diOH':'C24H38O4','dioxoOH':'C24H36O5'}
amines = {'Gly':'C2H5NO2','Ala':'C3H7NO2','Ser':'C3H7NO3','Pro':'C5H9NO2','Val':'C5H11NO2','Thr':'C4H9NO3','Cys':'C3H7NO2S','Leu':'C6H13NO2',
'Asn':'C4H8N2O3','Asp':'C4H7NO4','Gln':'C5H10N2O3','Lys':'C6H14N2O2','Glu':'C5H9NO4','Met':'C5H11NO2S','His':'C6H9N3O2','Phe':'C9H11NO2',
'Arg':'C6H14N4O2','Tyr':'C9H11NO3','Trp':'C11H12N2O2','Orn':'C5H12N2O2','Cit':'C6H13N3O3','Tau':'C2H7NO3S','GABA':'C4H9NO2','bAla':'C3H7NO2',
'Hyp':'C5H9NO3','Kyn':'C10H12N2O3','Put':'C4H12N2','Spd':'C7H19N3','Spm':'C10H26N4','Cad':'C5H14N2','Histamine':'C5H9N3','Tyramine':'C8H11NO',
'Dopamine':'C8H11NO2','Serotonin':'C10H12N2O','Tryptamine':'C10H12N2','PEA':'C8H11N','Ethanolamine':'C2H7NO','Agmatine':'C5H14N4',
'AcLys':'C8H16N2O3','Homoser':'C4H9NO3','AAA':'C6H11NO4','Hcy':'C4H9NO2S','NorLeu':'C6H13NO2','5AVA':'C5H11NO2','Anthranilic':'C7H7NO2',
'pABA':'C7H7NO2','Octopamine':'C8H11NO2','Norepi':'C8H11NO3','Methoxytyramine':'C9H13NO2','NAcSerotonin':'C12H14N2O2','Tryptophol':'C10H11NO',
'Aminoethylcys':'C5H12N2O2S','Glucosamine':'C6H13NO5','Creatinine':'C4H7N3O','Carnosine':'C9H14N4O3','Anserine':'C10H16N4O3','DOPA':'C9H11NO4',
'Hydroxylysine':'C6H14N2O3','Homoarg':'C7H16N4O2','Ornithine':'C5H12N2O2','Histidinol':'C6H11N3O','Pyridoxamine':'C8H12N2O2','Nicotinamide_NH':'C6H6N2O',
'Methylamine':'CH5N','Dimethylamine':'C2H7N','Ammonia':'H3N','Cysteamine':'C2H7NS','Choline':'C5H13NO','Betaine':'C5H11NO2','Sarcosine':'C3H7NO2',
'Allysine':'C6H11NO3','Pipecolic':'C6H11NO2','Tyr-OMe':'C10H13NO3','Glu-OMe':'C6H11NO4','Cystathionine':'C7H14N2O4S','Lanthionine':'C6H12N2O4S',
'Saccharopine':'C11H20N2O6','Mimosine':'C8H10N2O4','Theanine':'C7H14N2O3','Ala-Ala':'C6H12N2O3','Gly-Gly':'C4H8N2O3','Pro-Gly':'C7H12N2O3'}
res=[]
# mode A: oxo-BA reductive amination at C3 with amine A + amide at C24 with amine B
for on,of in oxo.items():
    for a,b in itertools.product(amines, repeat=2):
        c = parse(of)+parse(amines[a])+parse(amines[b]); c['O']-=1; c['H']-=2; c['O']-=1
        if any(v<0 for v in c.values()): continue
        ppm=(m(c)-Mobs)/Mobs*1e6
        if abs(ppm)<6 and ('Glu' in (a,b)):
            res.append((abs(ppm),ppm,'RA3:'+on, f"3-N-{a} ; 24-CO-{b}", fmt(c)))
# mode B: BA with two condensations (amide/ester) any two amines
for bn,bf in ba.items():
    for a,b in itertools.combinations_with_replacement(sorted(amines),2):
        c = parse(bf)+parse(amines[a])+parse(amines[b]); c['H']-=4; c['O']-=2
        if any(v<0 for v in c.values()): continue
        ppm=(m(c)-Mobs)/Mobs*1e6
        if abs(ppm)<6 and ('Glu' in (a,b) or 'Glu-OMe' in (a,b)):
            res.append((abs(ppm),ppm,'BA:'+bn, f"{a} + {b}", fmt(c)))
    # three condensations
    for a,b,d in itertools.combinations_with_replacement(sorted(amines),3):
        if 'Glu' not in (a,b,d): continue
        c = parse(bf)+parse(amines[a])+parse(amines[b])+parse(amines[d]); c['H']-=6; c['O']-=3
        if any(v<0 for v in c.values()): continue
        ppm=(m(c)-Mobs)/Mobs*1e6
        if abs(ppm)<6:
            res.append((abs(ppm),ppm,'BA3:'+bn, f"{a} + {b} + {d}", fmt(c)))
for r in sorted(res)[:80]:
    print(f"{r[1]:+7.2f} ppm  {r[2]:18s} {r[3]:40s} {r[4]}")
print(len(res))
