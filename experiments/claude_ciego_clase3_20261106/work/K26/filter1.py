import csv, sys
from rdkit import Chem
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')

path = sys.argv[1]
rows = list(csv.DictReader(open(path, encoding='utf-8')))
pats = {
    'N_iPr2': Chem.MolFromSmarts('[NX3;!$(N-C=O)]([CH1]([CH3])[CH3])[CH1]([CH3])[CH3]'),
    'N_Pr2': Chem.MolFromSmarts('[NX3;!$(N-C=O)]([CH2][CH2][CH3])[CH2][CH2][CH3]'),
    'N_iPrPr': Chem.MolFromSmarts('[NX3;!$(N-C=O)]([CH1]([CH3])[CH3])[CH2][CH2][CH3]'),
    'N_C3C3_quat': Chem.MolFromSmarts('[NX4+]([CH1,CH2;!R]([CH3,CH2])[CH3,CH2])'),
    'NEt3like': Chem.MolFromSmarts('[NX3]([CH2][CH3])[CH2][CH3]'),
}
out = []
for r in rows:
    m = Chem.MolFromSmiles(r['SMILES'])
    if m is None:
        continue
    hits = [k for k, p in pats.items() if m.HasSubstructMatch(p)]
    if any(h in hits for h in ('N_iPr2', 'N_Pr2', 'N_iPrPr')):
        out.append((int(r['PatentCount'] or 0), int(r['LiteratureCount'] or 0), r['CID'], r['SMILES'], r['Title'][:60], ','.join(hits)))
out.sort(reverse=True)
for o in out:
    print(*o, sep=' | ')
print('n =', len(out))
