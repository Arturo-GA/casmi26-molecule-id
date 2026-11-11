import itertools, sys
M = {'C':12.0, 'H':1.0078250319, 'N':14.0030740052, 'O':15.9949146221, 'P':30.97376151, 'S':31.97207069, 'Cl':34.96885271, 'Na':22.98976966}
E = 0.00054858
peaks = [247.1075, 202.0494, 156.0441, 130.0290, 276.0566, 175.0873, 682.4054]
ppm = float(sys.argv[1]) if len(sys.argv)>1 else 5
for mz in peaks:
    res = []
    for c in range(0, 45):
        for n in range(0, 10):
            for o in range(0, 16):
                for p in range(0, 2):
                    for s in range(0, 3):
                        base = c*12 + n*M['N'] + o*M['O'] + p*M['P'] + s*M['S'] - E
                        h = round((mz - base)/M['H'])
                        for hh in (h-1, h, h+1):
                            if hh < 0: continue
                            m = base + hh*M['H']
                            d = (mz-m)/m*1e6
                            if abs(d) <= ppm:
                                # RDBE for cation (even-electron check)
                                rdbe = c - hh/2 + n/2 + 1 + p*1.5  # crude
                                rdbe = c - (hh)/2 + (n+p)/2 + 1
                                res.append((abs(d), f"C{c}H{hh}N{n}O{o}P{p}S{s}", round(d,2), rdbe))
    res.sort()
    print(mz, [(r[1].replace('P0','').replace('S0','').replace('N0','').replace('O0',''), r[2], r[3]) for r in res if r[3] >= -0.5 and (r[3]*2)%2==1][:25])
