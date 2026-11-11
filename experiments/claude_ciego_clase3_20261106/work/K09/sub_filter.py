import csv, sys
from rdkit import Chem
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')
path = sys.argv[1]
pats = {
 'phenethyl_on_het': Chem.MolFromSmarts('[c;R1]1[c;R1][c;R1][c;R1][c;R1][c;R1]1[CH2][CH2][N,S]'),
 '1-phenylethyl_on_het': Chem.MolFromSmarts('[c;R1]1[c;R1][c;R1][c;R1][c;R1][c;R1]1[CH1]([CH3])[N,S]'),
 'methylbenzyl_on_het': Chem.MolFromSmarts('[CH3]c1ccccc1.[c;R1][CH2][N,S]'),
 'phenylthiazole': Chem.MolFromSmarts('c1ccccc1-c1[c,n][s,n,c][c,n][s,n,c]1'),
 '4-arylthiazol': Chem.MolFromSmarts('c1ccccc1-c1csc(N)n1'),
}
rows = list(csv.DictReader(open(path, encoding='utf-8')))
out = []
for r in rows:
    m = Chem.MolFromSmiles(r['ConnectivitySMILES'] or r['SMILES'])
    if m is None: continue
    hits = [k for k,p in pats.items() if m.HasSubstructMatch(p)]
    if hits and any(h in hits for h in ['phenethyl_on_het','1-phenylethyl_on_het','methylbenzyl_on_het']):
        out.append((r['CID'], r['key'], int(r['pop'] or 0), float(r['frag'] or 0), '|'.join(hits), r['ConnectivitySMILES'], r['Title'][:60]))
out.sort(key=lambda x: (-x[2], -x[3]))
print(len(out))
for o in out: print(*o, sep='\t')
