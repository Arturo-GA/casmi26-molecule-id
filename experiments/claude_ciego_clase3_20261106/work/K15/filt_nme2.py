import csv, sys
from rdkit import Chem
pat = {
 'NMe2_any': Chem.MolFromSmarts('[CH3][NX3]([CH3])'),
 'NMe2_aliph': Chem.MolFromSmarts('[CH3][NX3;!$(N-a);!$(N-C=O)]([CH3])[CX4]'),
 'NMe2_amide': Chem.MolFromSmarts('[CH3]N([CH3])C=O'),
 'NMe2_aryl': Chem.MolFromSmarts('[CH3]N([CH3])a'),
 'NEt': Chem.MolFromSmarts('[CH3][CH2][NX3]'),
}
rows = list(csv.DictReader(open(sys.argv[1], encoding='utf-8')))
print(len(rows), rows[0].keys())
for r in rows:
    smi = r.get('smiles') or r.get('SMILES')
    m = Chem.MolFromSmiles(smi) if smi else None
    if m is None: continue
    hits = [k for k,p in pat.items() if m.HasSubstructMatch(p)]
    if any(h.startswith('NMe2') for h in hits):
        print(hits, r.get('cid'), r.get('patents', r.get('pat')), smi, (r.get('name') or '')[:50])
