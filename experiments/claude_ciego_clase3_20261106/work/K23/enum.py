import itertools, sys
M = {'C':12.0,'H':1.00782503207,'N':14.0030740048,'O':15.99491461956,'F':18.99840322,'S':31.97207100,'Cl':34.96885268,'P':30.97376163}
E = 0.00054857990946
peaks = [313.04349,269.05347,268.04575,249.04665,241.05833,240.05226,227.04344,201.02686,177.02719,176.03195,157.02074,137.01439,134.93216,131.93353,65.01376]
def enum(mz, tol_ppm=6, maxC=20, maxN=4, maxO=8, maxF=6, maxS=2, maxCl=1, maxP=1):
    neutral = mz + E  # anion: neutral formula mass = mz + e
    res=[]
    for c in range(0,maxC+1):
        for n in range(0,maxN+1):
            for o in range(0,maxO+1):
                for f in range(0,maxF+1):
                    for s in range(0,maxS+1):
                        for cl in range(0,maxCl+1):
                            for p in range(0,maxP+1):
                                base = c*M['C']+n*M['N']+o*M['O']+f*M['F']+s*M['S']+cl*M['Cl']+p*M['P']
                                h = round((neutral-base)/M['H'])
                                if h<0 or h>40: continue
                                m = base+h*M['H']
                                ppm=(neutral-m)/m*1e6
                                if abs(ppm)<=tol_ppm:
                                    # rdbe of ion formula
                                    rdbe = c - (h+f+cl)/2 + (n+p)/2 + 1
                                    if rdbe < -0.5: continue
                                    if c==0 and mz>60: continue
                                    fs=''.join(f'{el}{k if k>1 else ""}' for el,k in [('C',c),('H',h),('N',n),('O',o),('F',f),('S',s),('Cl',cl),('P',p)] if k>0)
                                    res.append((abs(ppm),fs,round(ppm,1),rdbe))
    res.sort()
    return res
for mz in peaks:
    r=enum(mz)
    print(mz, len(r))
    for x in r[:25]:
        print('   ',x[1],x[2],'rdbe',x[3])
