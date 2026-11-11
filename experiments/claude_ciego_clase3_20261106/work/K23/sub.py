import itertools, sys
M = {'C':12.0,'H':1.00782503207,'N':14.0030740048,'O':15.99491461956,'F':18.99840322}
E = 0.00054857990946
peaks = [(313.04349,0.402),(269.05347,0.916),(268.04575,0.0022),(249.04665,0.00133),(241.05833,0.00608),(240.05226,0.00398),(227.04344,0.00132),(201.02686,0.00185),(177.02719,1.0),(176.03195,0.00131),(157.02074,0.00233),(137.01439,0.00143),(65.01376,0.00319)]
def run(prec):
    print('precursor ion', prec)
    for mz,inten in peaks:
        out=[]
        for c in range(prec['C']+1):
            for n in range(prec['N']+1):
                for o in range(prec['O']+1):
                    for f in range(prec['F']+1):
                        for h in range(prec['H']+1):
                            m = c*M['C']+h*M['H']+n*M['N']+o*M['O']+f*M['F']+E
                            ppm=(mz-m)/m*1e6
                            if abs(ppm)<=8:
                                rdbe = c-(h+f)/2+n/2+1
                                if rdbe<0: continue
                                out.append((abs(ppm), f'C{c}H{h}N{n}O{o}F{f}', round(ppm,1), rdbe))
        out.sort()
        print(f'  {mz:10.5f} {inten:7.4f}', '; '.join(f'{x[1]} {x[2]}ppm rdbe{x[3]}' for x in out[:4]) or '-')
run({'C':16,'H':7,'N':2,'O':3,'F':2})
run({'C':13,'H':8,'N':2,'O':4,'F':3})
