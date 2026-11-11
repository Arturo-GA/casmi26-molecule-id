import sys, itertools
M = {'C':12.0,'H':1.0078250319,'N':14.0030740052,'O':15.9949146221,'S':31.97207069,'P':30.97376151}
E = 0.00054858
def enum(mz, ppm=5, maxC=45, maxN=8, maxO=12, charge=1, S=0, P=0):
    out=[]
    target = mz + E*charge  # neutral mass of ion formula
    for c in range(0,maxC+1):
        for n in range(0,maxN+1):
            for o in range(0,maxO+1):
                for s in range(0,S+1):
                  for p in range(0,P+1):
                    rest = target - c*M['C'] - n*M['N'] - o*M['O'] - s*M['S'] - p*M['P']
                    h = round(rest/M['H'])
                    if h<0: continue
                    m = c*M['C']+n*M['N']+o*M['O']+h*M['H']+s*M['S']+p*M['P']
                    err = (m-target)/mz*1e6
                    if abs(err)<=ppm:
                        rdbe = c - h/2 + n/2 + 1 + p*1.5 - p*1.5
                        out.append((abs(err), f"C{c}H{h}N{n}O{o}"+(f"S{s}" if s else "")+(f"P{p}" if p else ""), round(err,2), rdbe))
    return sorted(out)
for mz in [float(x) for x in sys.argv[1:]]:
    print('==', mz)
    for r in enum(mz)[:25]:
        print('  ', r[1], r[2], 'ppm', 'rdbe', r[3])
