import csv, sys
from rdkit import Chem
rows = list(csv.DictReader(open(sys.argv[1], encoding='utf-8')))
print(len(rows), rows[0].keys())
pat = Chem.MolFromSmarts('[CH3][NX3;!$(N-C=O);!$(N-a)][CH3]')  # aliphatic tertiary dimethylamine, not amide, not aniline
pat_amide = Chem.MolFromSmarts('[CH3]N([CH3])C=O')
pat_aniline = Chem.MolFromSmarts('[CH3]N([CH3])a')
out = {'amine':[], 'amide':[], 'aniline':[]}
smikey = [k for k in rows[0].keys() if 'smiles' in k.lower()][0]
for r in rows:
    m = Chem.MolFromSmiles(r[smikey])
    if m is None: continue
    if m.HasSubstructMatch(pat): out['amine'].append(r)
    elif m.HasSubstructMatch(pat_amide): out['amide'].append(r)
    elif m.HasSubstructMatch(pat_aniline): out['aniline'].append(r)
for k,v in out.items():
    print('==', k, len(v))
    for r in v[:80]:
        print(' ', r.get('cid', r.get('CID','')), r.get('patents', r.get('pat','')), r.get('literature', r.get('lit','')), r[smikey], (r.get('name') or r.get('title') or '')[:50])
