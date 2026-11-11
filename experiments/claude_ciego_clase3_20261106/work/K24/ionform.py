import sys, itertools
M = {'C':12.0, 'H':1.00782503207, 'N':14.0030740048, 'O':15.99491461956, 'S':31.97207100, 'P':30.97376163}
E = 0.00054858
def enum(mz, ppm=8, maxC=45, maxN=4, maxO=12, maxS=1, maxP=0):
    out=[]
    for c in range(0, maxC+1):
        for n in range(0, maxN+1):
            for o in range(0, maxO+1):
                for s in range(0, maxS+1):
                    for p in range(0, maxP+1):
                        rest = mz + E - (c*M['C'] + n*M['N'] + o*M['O'] + s*M['S'] + p*M['P'])
                        h = round(rest / M['H'])
                        if h < 0: continue
                        m = c*M['C'] + h*M['H'] + n*M['N'] + o*M['O'] + s*M['S'] + p*M['P'] - E
                        err = (mz - m)/m*1e6
                        if abs(err) <= ppm:
                            # RDBE for ion (even electron cation): C - H/2 + N/2 + 1
                            rdbe = c - h/2 + n/2 + p/2 + 1
                            if rdbe < -0.5: continue
                            out.append((abs(err), f"C{c}H{h}N{n}O{o}S{s}P{p}", round(err,2), rdbe))
    out.sort()
    return out
if __name__ == '__main__':
    ppm = float(sys.argv[1])
    for a in sys.argv[2:]:
        mz = float(a)
        r = enum(mz, ppm=ppm)
        print(mz, [(f, e, rd) for _, f, e, rd in r[:14]])
