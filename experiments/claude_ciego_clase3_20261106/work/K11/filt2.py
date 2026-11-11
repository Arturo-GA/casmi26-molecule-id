import csv, sys
from rdkit import Chem
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')
fn = sys.argv[1]
pat_ind = Chem.MolFromSmarts('c1ccc2c(c1)cc[nX3]2')
pat_amide = Chem.MolFromSmarts('[CX3](=O)[NX3]')
rows = list(csv.DictReader(open(fn, encoding='utf-8')))
out = []
for r in rows:
    m = Chem.MolFromSmiles(r['SMILES'])
    if m is None: continue
    if len(Chem.GetMolFrags(m)) > 1: continue
    ni = len(m.GetSubstructMatches(pat_ind))
    na = len(m.GetSubstructMatches(pat_amide))
    if ni >= 2:
        out.append((ni, na, r['CID'], r['PatentCount'], r['LiteratureCount'], float(r['frag']), r['SMILES'], r['Title'][:70]))
out.sort(key=lambda x: -x[5])
print(len(out), 'single-component with >=2 indoles')
for o in out:
    print(*o)
