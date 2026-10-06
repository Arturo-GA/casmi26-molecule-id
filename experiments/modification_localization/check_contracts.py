import numpy as np
from rdkit import Chem
from run import signatures,fragments,align,top1

# Known terminal substitution: methanol and methylamine share methane core.
a=signatures(Chem.MolFromSmiles('CO'));b=signatures(Chem.MolFromSmiles('CN'))
assert any(x[0]==y[0] and x[2]!=y[2] for x in a for y in b)
# Shift direction and one-to-one matching must hold in both mass directions.
p=align((np.array([40.,60.]),np.ones(2)),(np.array([40.,74.]),np.ones(2)),14.)
assert len(p)==2 and sum(r[3] for r in p)==1
p=align((np.array([40.,74.]),np.ones(2)),(np.array([40.,60.]),np.ones(2)),-14.)
assert len(p)==2 and sum(r[3] for r in p)==1
assert top1(np.zeros(4),{1})==.25
assert top1(np.array([0.,1.,1.,0.]),{1,2})==1
fs=fragments(Chem.MolFromSmiles('CCO'))
assert fs and all(0<len(f)<3 and mass>0 for mass,f in fs)
assert any(f==(2,) and abs(mass-17.00273965)<1e-6 for mass,f in fs)
print('PASS: shared core, alignment sign, one-to-one matches, symmetry/ties, fragment mass')
