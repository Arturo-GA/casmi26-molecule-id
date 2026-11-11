import csv, sys
from rdkit import Chem
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')
path = sys.argv[1]
pats = {
 'tryptamine_NH': Chem.MolFromSmarts('[NX3;H1,H2]CCc1c[nH]c2ccccc12'),
 'tryptamide': Chem.MolFromSmarts('O=C[NX3;H1]CCc1c[nH]c2ccccc12'),
 'tryptamide_any': Chem.MolFromSmarts('O=C[NX3]CCc1c[nH]c2ccccc12'),
 'tryptamine_any': Chem.MolFromSmarts('NCCc1c[nH]c2ccccc12'),
 'indole': Chem.MolFromSmarts('c1ccc2[nH]ccc2c1'),
 'indole_any': Chem.MolFromSmarts('c1ccc2nccc2c1'),
 'cyclobutane': Chem.MolFromSmarts('[C;R1]1[C;R1][C;R1][C;R1]1'),
}
rows = list(csv.DictReader(open(path, encoding='utf-8')))
out = []
for r in rows:
    m = Chem.MolFromSmiles(r['SMILES'])
    if m is None: continue
    if len(Chem.GetMolFrags(m))>1: continue
    c = {k: len(m.GetSubstructMatches(p)) for k,p in pats.items()}
    out.append((c, r))
print('total single-component', len(out))
for key in ['tryptamide','tryptamide_any','tryptamine_any','indole_any']:
    sel = [x for x in out if x[0][key]>=1]
    print('\n==', key, '>=1 :', len(sel))
    sel.sort(key=lambda x: (-x[0][key], -float(x[1]['frag'])))
    for c, r in sel[:40]:
        print(r['CID'], c['tryptamide'], c['tryptamine_any'], c['indole_any'], 'pat',r['PatentCount'],'lit',r['LiteratureCount'], 'frag %.3f'%float(r['frag']), r['SMILES'][:110])
