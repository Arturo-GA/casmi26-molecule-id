import json, itertools, sys
M = {'C':12.0, 'H':1.00782503207, 'N':14.0030740048, 'O':15.99491461956}
E = 0.00054858
pk = json.load(open(r"C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/packets/K14.json"))
maxf = dict(C=13,H=18,N=3,O=3)
def subs(mz, charge, tol=6.0):
    out=[]
    for c in range(0,14):
        for n in range(0,4):
            for o in range(0,4):
                for h in range(0,19):
                    m = c*M['C']+h*M['H']+n*M['N']+o*M['O']
                    ion = m - E if charge>0 else m + E
                    ppm = (mz-ion)/ion*1e6
                    if abs(ppm)<=tol:
                        rdbe = c - h/2 + n/2 + 1
                        out.append((f"C{c}H{h}N{n}O{o}", round(ppm,1), rdbe))
    return out
for sp in pk['spectra']:
    ch = 1 if sp['ionization_mode']=='positive' else -1
    print('VIEW', sp['view'], sp['adduct'])
    for mz,it in sp['peaks']:
        s = subs(mz, ch)
        print(f"  {mz:10.5f} {it:7.4f}  ", s)
