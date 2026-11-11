import sys
M = {'C':12.0,'H':1.0078250319,'N':14.0030740052,'O':15.9949146221,'S':31.97207069}
E = 0.00054858
def enum(mz, ppm=8, maxN=6, maxO=10, S=0):
    out=[]
    t = mz + E
    for c in range(1,50):
        for n in range(0,maxN+1):
            for o in range(0,maxO+1):
              for s in range(0,S+1):
                rest = t - c*12 - n*M['N'] - o*M['O'] - s*M['S']
                h = round(rest/M['H'])
                if h<0 or h>2*c+n+3: continue
                mm = c*12+n*M['N']+o*M['O']+h*M['H']+s*M['S']
                err=(mm-t)/mz*1e6
                rdbe = c - h/2 + n/2 + 1
                if abs(err)<=ppm and rdbe>=0:
                    out.append((abs(err), f"C{c}H{h}"+(f"N{n}" if n else "")+(f"O{o}" if o else "")+(f"S{s}" if s else ""), round(err,1), rdbe))
    return sorted(out)
for mz in [float(x) for x in sys.argv[1:]]:
    print('==', mz, [ (r[1], r[2], r[3]) for r in enum(mz)[:12]])
