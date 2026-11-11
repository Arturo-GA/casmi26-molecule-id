import csv, sys
from rdkit import Chem
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')
fn = sys.argv[1]
rows = list(csv.DictReader(open(fn, encoding='utf-8')))
pats = {
 'tBu': Chem.MolFromSmarts('[CH3]C([CH3])([CH3])[#6]'),
 'tBu_ar': Chem.MolFromSmarts('[CH3]C([CH3])([CH3])c'),
 'phenolOH': Chem.MolFromSmarts('[OX2H]c'),
 'thiazole': Chem.MolFromSmarts('c1scnc1'),
 'thiophene': Chem.MolFromSmarts('c1sccc1'),
 'primNH2_C': Chem.MolFromSmarts('[NX3H2][CX4]'),
 'primNH2_any': Chem.MolFromSmarts('[NX3H2]'),
 'CH2NH2_ar': Chem.MolFromSmarts('[NX3H2][CH2]c'),
 'amide_prim': Chem.MolFromSmarts('[NX3H2]C(=O)'),
 'amidine': Chem.MolFromSmarts('[NX3H2]C=[NX2]'),
}
out = []
for r in rows:
    m = Chem.MolFromSmiles(r['SMILES'])
    if m is None: continue
    f = {k: len(m.GetSubstructMatches(p)) for k, p in pats.items()}
    out.append((r, f))
# print those with >=1 tBu or tert carbon and primary NH2
print('== with 2 aromatic tBu ==')
for r, f in out:
    if f['tBu_ar'] >= 2:
        print(r['CID'], r['PatentCount'], r['LiteratureCount'], round(float(r['frag']),3), r['key'], r['ConnectivitySMILES'], f['phenolOH'], f['primNH2_any'])
print('== with tBu (any) + primary NH2 ==')
for r, f in out:
    if f['tBu'] >= 1 and f['primNH2_any'] >= 1 and f['tBu_ar'] < 2:
        print(r['CID'], r['PatentCount'], r['LiteratureCount'], round(float(r['frag']),3), r['key'], r['ConnectivitySMILES'])
print('== aminomethyl-thiazole ==')
for r, f in out:
    if f['thiazole'] and f['CH2NH2_ar']:
        print(r['CID'], r['PatentCount'], r['LiteratureCount'], round(float(r['frag']),3), r['key'], r['ConnectivitySMILES'])
print('== top by patents ==')
for r, f in sorted(out, key=lambda x: -int(x[0]['PatentCount'] or 0))[:30]:
    print(r['CID'], r['PatentCount'], r['LiteratureCount'], round(float(r['frag']),3), r['key'], r['ConnectivitySMILES'], (r['Title'] or '')[:60])
