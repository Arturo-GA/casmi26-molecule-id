from rdkit import Chem
import numpy as np
from run import signatures,energy,eligible,old

def common(a,b):
    aa=signatures(Chem.MolFromSmiles(a));bb=signatures(Chem.MolFromSmiles(b))
    return [(x,y) for x in aa for y in bb if x['rooted']==y['rooted'] and x['element']!=y['element']]
assert common('Oc1ccccc1F','Oc1ccccc1Cl')
# An unrooted core alone would incorrectly accept a change of position too.
assert not common('Oc1ccccc1F','Oc1ccc(Cl)cc1')
assert common('CCO','CCN')
assert not eligible(Chem.MolFromSmiles('C[N+](C)(C)C'))
assert not eligible(Chem.MolFromSmiles('CC.CC'))
assert energy([20],'eV')==20
assert energy([20,40],'eV') is None
assert energy([20],'NCE') is None
assert energy([float('nan')],'eV') is None
assert old.top1(np.zeros(5),{1})==.2
print('PASS: rooted change location, neutral connected molecules, energy validation, ties')
