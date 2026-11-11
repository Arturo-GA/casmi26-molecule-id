import sys
M = {'C':12.0, 'H':1.0078250319, 'N':14.0030740052, 'O':15.9949146221, 'P':30.97376151, 'S':31.97207069, 'Cl':34.96885271, 'F':18.99840320, 'Br':78.9183376}
E = 0.00054858
peaks = [float(x) for x in sys.argv[2:]]
ppm = float(sys.argv[1])
for mz in peaks:
    res = []
    for c in range(0, 50):
        for n in range(0, 10):
            for o in range(0, 14):
                for s in range(0, 2):
                  for f in range(0, 7):
                    for cl in range(0, 3):
                        base = c*12 + n*M['N'] + o*M['O'] + s*M['S'] + f*M['F'] + cl*M['Cl'] - E
                        h = round((mz - base)/M['H'])
                        for hh in (h,):
                            if hh < 0: continue
                            m = base + hh*M['H']
                            d = (mz-m)/m*1e6
                            if abs(d) <= ppm:
                                rdbe = c - (hh+f+cl)/2 + n/2 + 1
                                if rdbe < -0.5 or (rdbe*2) % 2 != 1: continue
                                name = f"C{c}H{hh}" + (f"N{n}" if n else "") + (f"O{o}" if o else "") + (f"S{s}" if s else "") + (f"F{f}" if f else "") + (f"Cl{cl}" if cl else "")
                                res.append((abs(d), name, round(d,2), rdbe))
    res.sort()
    print(mz, res[:20])
