import json, itertools, sys
M={'C':12.0,'H':1.0078250319,'N':14.0030740052,'O':15.9949146221}
E=0.00054858
pk=json.load(open(sys.argv[1]))
def enum(maxc,ion_mass,charge,tol_ppm=8):
    res=[]
    for c in range(0,maxc['C']+1):
        for n in range(0,maxc['N']+1):
            for o in range(0,maxc['O']+1):
                for h in range(0,maxc['H']+1):
                    m=c*M['C']+h*M['H']+n*M['N']+o*M['O']-charge*E
                    ppm=(ion_mass-m)/m*1e6
                    if abs(ppm)<=tol_ppm:
                        # rdbe
                        rdbe=c-h/2+n/2+1
                        if rdbe< -0.5: continue
                        res.append((f"C{c}H{h}N{n}O{o}",round(ppm,1),rdbe))
    return res
for sp in pk['spectra']:
    ch = 1 if sp['ionization_mode']=='positive' else -1
    maxc={'C':13,'H':18 if ch==1 else 16,'N':3,'O':3}
    print('view',sp['view'],sp['adduct'])
    for mz,it in sp['peaks']:
        r=enum(maxc,mz,ch)
        print(f"  {mz:10.5f} {it:7.4f} ", r)
