import itertools, sys
M = {'C':12.0, 'H':1.00782503207, 'N':14.0030740048, 'O':15.99491461956, 'S':31.97207100, 'P':30.97376163}
E = 0.00054858
peaks = [628.40002, 548.44092, 530.43109, 459.39392, 414.33627, 414.28021, 301.43085, 288.9223, 174.16061, 166.075, 129.10229, 99.1091, 86.09692, 163.20767, 148.21748, 68.99487, 62.02921, 61.07431]
tol_ppm = float(sys.argv[1]) if len(sys.argv) > 1 else 5.0
maxN = 6; maxS = 2; maxP = 1
for mz in peaks:
    res = []
    for c in range(0, 50):
        for n in range(0, maxN+1):
            for s in range(0, maxS+1):
                for p in range(0, maxP+1):
                    for o in range(0, 14):
                        base = c*M['C'] + n*M['N'] + o*M['O'] + s*M['S'] + p*M['P'] - E
                        h = round((mz - base)/M['H'])
                        if h < 0 or h > 2*c + n + 4: continue
                        m = base + h*M['H']
                        ppm = (mz - m)/mz*1e6
                        if abs(ppm) <= tol_ppm:
                            # rdbe for ion (even-electron cation): C - H/2 + N/2 + 1 ; with P as trivalent
                            rdbe = c - h/2 + (n+p)/2 + 1
                            if rdbe < 0: continue
                            if rdbe != int(rdbe) and False: continue
                            res.append((abs(ppm), f"C{c}H{h}" + (f"N{n}" if n else "") + (f"O{o}" if o else "") + (f"P{p}" if p else "") + (f"S{s}" if s else ""), round(ppm,2), rdbe))
    res.sort()
    print(f"{mz:.4f}: " + "; ".join(f"{f} {pp:+.2f}ppm rdbe{r}" for _, f, pp, r in res[:14]))
