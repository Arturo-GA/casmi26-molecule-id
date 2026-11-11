import itertools, re
from collections import Counter
mass = {'C':12.0,'H':1.0078250319,'N':14.0030740052,'O':15.9949146221,'S':31.97207069,'P':30.97376151}
def parse(f):
    c=Counter()
    for el,n in re.findall(r'([A-Z][a-z]?)(\d*)', f):
        c[el]+= int(n) if n else 1
    return c
def m(c): return sum(mass[e]*n for e,n in c.items())
def fmt(c):
    return ''.join(f"{e}{c[e] if c[e]!=1 else ''}" for e in ['C','H','N','O','S','P'] if c[e]>0)
Mobs = 684.42401 - 1.00727646
cores = {
 'LCA C24H40O3':'C24H40O3','diOH C24H40O4':'C24H40O4','triOH C24H40O5':'C24H40O5','tetraOH C24H40O6':'C24H40O6',
 'oxo C24H38O3':'C24H38O3','oxoOH C24H38O4':'C24H38O4','oxodiOH C24H38O5':'C24H38O5','dioxo C24H36O4':'C24H36O4',
 'dioxoOH C24H36O5':'C24H36O5','ene-OH C24H38O3':'C24H38O3','nor-diOH C23H38O4':'C23H38O4','homo-diOH C25H42O4':'C25H42O4',
 'C27 THCA C27H46O5':'C27H46O5','DHCA C27H46O4':'C27H46O4','diOH-ene C24H38O4':'C24H38O4'
}
aas = {'Gly':'C2H5NO2','Ala':'C3H7NO2','Ser':'C3H7NO3','Pro':'C5H9NO2','Val':'C5H11NO2','Thr':'C4H9NO3','Cys':'C3H7NO2S','Leu':'C6H13NO2',
'Asn':'C4H8N2O3','Asp':'C4H7NO4','Gln':'C5H10N2O3','Lys':'C6H14N2O2','Glu':'C5H9NO4','Met':'C5H11NO2S','His':'C6H9N3O2','Phe':'C9H11NO2',
'Arg':'C6H14N4O2','Tyr':'C9H11NO3','Trp':'C11H12N2O2','Orn':'C5H12N2O2','Cit':'C6H13N3O3','Tau':'C2H7NO3S','GABA':'C4H9NO2','bAla':'C3H7NO2',
'Hyp':'C5H9NO3','Kyn':'C10H12N2O3','Put':'C4H12N2','Spd':'C7H19N3','Spm':'C10H26N4','Cad':'C5H14N2','Histamine':'C5H9N3','Tyramine':'C8H11NO',
'Dopamine':'C8H11NO2','Serotonin':'C10H12N2O','Tryptamine':'C10H12N2','PEA':'C8H11N','Ethanolamine':'C2H7NO','Agmatine':'C5H14N4','Carnitine':'C7H15NO3',
'Urea_CO':'CO','AcetylLys':'C8H16N2O3','NMeGlu':'C6H11NO4','Homoser':'C4H9NO3','DAP':'C3H8N2O2','DAB':'C4H10N2O2','AAA':'C6H11NO4','Hcy':'C4H9NO2S',
'Glucosamine':'C6H13NO5','Hexose':'C6H12O6','GlcA':'C6H10O7','Sulfate':'H2SO4','Phosphate':'H3PO4','Glycerol':'C3H8O3','Choline':'C5H14NO','Creatine':'C4H9N3O2',
'pAminoPhe':'C9H12N2O2','Dimethylglycine':'C4H9NO2','Sarcosine':'C3H7NO2','NAcGlu':'C7H11NO5','Acetate':'C2H4O2','Succinate':'C4H6O4','Malonate':'C3H4O4'}
res=[]
for cn,cf in cores.items():
    for k in [1,2]:
        for combo in itertools.combinations_with_replacement(sorted(aas),k):
            if 'Glu' not in combo and k==1: pass
            c = parse(cf)
            for a in combo: c += parse(aas[a])
            # subtract waters: one per condensation
            c['H'] -= 2*k; c['O'] -= k
            if any(v<0 for v in c.values()): continue
            # optional extra: none
            mm = m(c)
            ppm = (mm-Mobs)/Mobs*1e6
            if abs(ppm) < 15:
                res.append((abs(ppm), ppm, cn, '+'.join(combo), fmt(c)))
for r in sorted(res)[:60]:
    print(f"{r[1]:+7.2f} ppm  {r[2]:22s} {r[3]:25s} {r[4]}")
