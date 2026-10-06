import numpy as np
from run import scalar_energy,featurize,representation,stable
assert scalar_energy([20],'eV')==20
assert scalar_energy([20,40],'eV') is None
assert scalar_energy([20],'NCE') is None
assert scalar_energy([float('nan')],'eV') is None
a=featurize([10,20,999],[1,4,8],100)
assert a.dtype==np.float32 and np.isfinite(a).all() and a[999]==0
lo=np.array([[1.,2.]]);hi=np.array([[3.,4.]]);meta=np.array([[.2,.4,0.]])
assert np.array_equal(representation(lo,hi,meta,'collapsed',np.array([1])),representation(hi,lo,meta,'collapsed',np.array([1])))
assert np.array_equal(representation(lo,hi,meta,'unordered',np.array([1])),representation(hi,lo,meta,'unordered',np.array([1])))
assert not np.array_equal(representation(lo,hi,meta,'ordered',np.array([1])),representation(hi,lo,meta,'ordered',np.array([1])))
for residue in [0,1]:
    keys=[str(i) for i in range(1000) if stable(str(i))%10==residue]
    signs={stable('energy_flip:'+k)%2 for k in keys}
    assert signs=={0,1},'Shuffled control must not encode the split'
print('PASS: individual eV restriction, peak cleaning, invariant controls and directed contrast')
