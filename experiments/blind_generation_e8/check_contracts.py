import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from run import predict,evaluate,CachedGenerator,e7

mass=200.
measured=np.array([mass+e7.PROTON,mass-e7.PROTON,mass+e7.NH4-e7.E_MASS])
assert np.allclose(e7.neutral_mass(measured,np.array(['[M+H]+','[M-H]-','[M+NH4]+'],object)),mass)
assert np.isnan(e7.neutral_mass(np.array([201.]),np.array(['unknown'],object))[0])
g=CachedGenerator(['*[H]','*O','*N','*CC'])
target='CCc1ccc(-c2ccccc2)cc1';m=Chem.MolFromSmiles(target)
target_mass=Descriptors.ExactMolWt(m);truth=g.identity(target)[0]
pool=predict(target_mass,np.array([0]),np.array([.8]),['Oc1ccc(-c2ccccc2)cc1'],g)
assert evaluate(pool,truth)['truth_generated']
assert all(abs(Descriptors.ExactMolWt(Chem.MolFromSmiles(r['smiles']))-target_mass)<=target_mass*10e-6 for r in pool)
assert evaluate([],truth)['mrr25']==0
metric=evaluate([dict(key='a',score=.5),dict(key='b',score=.5)],'a')
assert metric['top1']==.5 and metric['mrr25']==.75 and metric['uniform_mrr25']==.75
assert predict(target_mass,np.array([0]),np.array([0.]),['Oc1ccc(-c2ccccc2)cc1'],g)==[]
print('PASS: adduct mass inference, formula-free prediction, generated masses, missing targets and ranking ties')
