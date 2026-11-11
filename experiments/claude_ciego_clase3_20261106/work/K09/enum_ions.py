import itertools
m = {'C':12.0,'H':1.00782503207,'N':14.0030740048,'O':15.99491461956,'S':31.97207100,'P':30.97376163,'F':18.99840322,'Cl':34.96885268}
e = 0.00054858
peaks = [51.02338,53.03907,77.0389,79.05438,91.05408,93.99883,95.04909,103.05417,105.06984,135.0262,150.03691,151.02188,161.99634,162.03726,173.91006,173.92336,176.03999,177.04802,189.04787,190.05479,281.11066]
for p in peaks:
    res=[]
    for c in range(0,20):
        for n in range(0,5):
            for o in range(0,7):
                for s in range(0,3):
                    for cl in range(0,2):
                      for P in range(0,2):
                        base = c*m['C']+n*m['N']+o*m['O']+s*m['S']+cl*m['Cl']+P*m['P']
                        h = round((p+e-base)/m['H'])
                        if h<0 or h>40: continue
                        mass = base+h*m['H']-e
                        ppm=(p-mass)/mass*1e6
                        if abs(ppm)<5:
                            # rdbe
                            rdbe = c - (h+cl)/2 + (n+P)/2 + 1
                            if rdbe < -0.5: continue
                            f=f"C{c}H{h}"+(f"N{n}" if n else "")+(f"O{o}" if o else "")+(f"S{s}" if s else "")+(f"Cl{cl}" if cl else "")+(f"P{P}" if P else "")
                            res.append((abs(ppm),f,round(ppm,2),rdbe))
    res.sort()
    print(p, [(f,pp,r) for _,f,pp,r in res[:8]])
