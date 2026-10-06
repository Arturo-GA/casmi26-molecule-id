from rdkit import Chem
from rdkit.Chem import rdMolDescriptors
from run import generate,composition,ranking

# Two inequivalent hydroxyl sites: formula alone leaves two amino-alcohol isomers.
reference=Chem.MolFromSmiles('CC(O)CO')
query=Chem.MolFromSmiles('CC(N)CO')
pool,audit=generate(reference,composition(query),rdMolDescriptors.CalcMolFormula(query))
assert len(pool)==2
truth=Chem.MolToInchiKey(query).split('-')[0]
assert truth in pool
assert all(rdMolDescriptors.CalcMolFormula(Chem.MolFromSmiles(r['smiles']))==rdMolDescriptors.CalcMolFormula(query) for r in pool.values())
keys=sorted(pool)
assert ranking([0,0],keys,truth)==dict(top1=.5,mrr25=.75)
assert ranking([],[],truth)==dict(top1=0.,mrr25=0.)
# Symmetric substitution positions must produce one molecule, not duplicate votes.
r=Chem.MolFromSmiles('OCCO');q=Chem.MolFromSmiles('NCCO')
p,a=generate(r,composition(q),rdMolDescriptors.CalcMolFormula(q))
assert len(p)==1 and len(next(iter(p.values()))['sites'])==2
print('PASS: formula-only generation, two distinct isomers, symmetry deduplication, ranking ties and failures')
