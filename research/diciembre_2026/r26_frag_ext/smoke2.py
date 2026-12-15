import time, numpy as np, sys
sys.path.insert(0,'/tmp/r26')
import frag_ext as F
S = "COc1cc(-c2oc3cc(O)cc(O)c3c(=O)c2O)ccc1O"
prec=317.0656
# picos con aparicion escalonada: cada pico entra a una CE distinta
mzs  = [302.0421,274.0472,165.0182,153.0182,137.0233,121.0284,109.0284]
onset= [10.,10.,20.,20.,30.,30.,40.]
spectra=[]
for ce in (10.,20.,30.,40.):
    mz=[prec]; it=[1.0]
    for m,o in zip(mzs,onset):
        mz.append(m); it.append(0.4 if ce>=o else 0.001)
    spectra.append({'mz':np.array(mz),'it':np.array(it),'prec':prec,'mode':'positive','ce':ce})
t=time.time(); z1=F.z1_score(S,spectra); print("z1:",round(z1,4),"%.3fs"%(time.time()-t))
t=time.time(); z2=F.z2_score(S,spectra); print("z2:",round(z2,4),"%.3fs"%(time.time()-t))
# control con orden invertido de aparicion
spectra2=[]
for ce in (10.,20.,30.,40.):
    mz=[prec]; it=[1.0]
    for m,o in zip(mzs,onset[::-1]):
        mz.append(m); it.append(0.4 if ce>=o else 0.001)
    spectra2.append({'mz':np.array(mz),'it':np.array(it),'prec':prec,'mode':'positive','ce':ce})
print("z2 invertido:",round(F.z2_score(S,spectra2),4))
# coste de 1000 candidatos
import random
t=time.time()
for i in range(200): F.z1_score(S,spectra)
print("z1 x200 (cache frag):","%.3fs"%(time.time()-t))
