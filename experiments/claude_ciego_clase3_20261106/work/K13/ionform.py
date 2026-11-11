# Enumera formulas ionicas (cation EE, z=1) para una m/z dada
import sys, itertools
M = {'C':12.0,'H':1.00782503223,'N':14.00307400443,'O':15.99491461957}
E = 0.000548579909065
mz = float(sys.argv[1]); ppm = float(sys.argv[2]); maxN = int(sys.argv[3]) if len(sys.argv)>3 else 6
out=[]
for n in range(0,maxN+1):
  for o in range(0,16):
    for c in range(1,60):
      rest = mz + E - c*12 - n*M['N'] - o*M['O']
      h = round(rest/M['H'])
      if h<0: continue
      err = (c*12+h*M['H']+n*M['N']+o*M['O']-E - mz)/mz*1e6
      if abs(err)<=ppm:
        r = c - h/2 + n/2 + 1
        if r>=0 and abs(r-round(r))>0.1:  # EE cation: half-integer
          out.append((abs(err), f'C{c}H{h}N{n}O{o}', round(err,2), r))
for x in sorted(out)[:30]: print(x[1:])
