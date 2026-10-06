import json
from pathlib import Path
import numpy as np
from rdkit import Chem,RDLogger
from rdkit.Chem import Descriptors
from group_engine import SmallGroupGenerator,decompose_groups,join_group
RDLogger.DisableLog('rdApp.*')
groups=['*[H]','*O','*N','*C','*CC','*OC','*S','*F','*Cl']
g=SmallGroupGenerator(groups)
reference='Oc1ccc(-c2ccccc2)cc1';target='CCc1ccc(-c2ccccc2)cc1'
mass=Descriptors.ExactMolWt(Chem.MolFromSmiles(target));truth=g.identity(target)[0]
products=g.generate(reference,mass)
assert truth in {g.identity(s)[0] for s in products}
assert all(abs(Descriptors.ExactMolWt(Chem.MolFromSmiles(s))-mass)<=mass*10e-6 for s in products)
for core,group,nc,ng in decompose_groups(reference):
    rebuilt=join_group(core,group)
    assert rebuilt is not None and g.identity(Chem.MolToSmiles(rebuilt))[0]==g.identity(reference)[0]
base=['C','CC','CCC','CCCC','CCCCC','CCCCCC']
pool=dict(index={'ref':0},smiles=np.array([reference],dtype=object))
out,diag=g.augment(mass,base,[('ref',.8)],pool,.1)
assert out[:5]==base[:5] and diag['inserted']>0 and len(out)<=25
out,diag=g.augment(mass,base,[('ref',.8)],pool,.8)
assert out==base and diag['skip_direct']
manifest=json.loads((Path(__file__).resolve().parents[2]/'experiments/patterns_pilot/run_v3/split_manifest.json').read_text())['molecules']
checked=0
for r in [v for v in manifest if v['split']=='train'][:30]:
    for core,group,nc,ng in decompose_groups(r['smiles']):
        rebuilt=join_group(core,group)
        assert rebuilt is not None
        assert g.identity(Chem.MolToSmiles(rebuilt))[0]==g.identity(r['smiles'])[0]
        checked+=1
print('PASS: generation mass, known target, protected top5/direct hits, real-molecule reconstructions',checked)
