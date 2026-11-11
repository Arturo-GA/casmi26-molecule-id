import csv, sys
from rdkit import Chem
pats = {
 'NMe2_any': '[CH3][NX3]([CH3])',
 'NMe2_amine': '[CH3][NX3;!$(N-C=O);!$(N-a);!$(N-S)]([CH3])',
 'NMe2_amide': '[CH3]N([CH3])C=O',
 'oxindole': 'O=C1Nc2ccccc2C1',
 'oxindoleNsub': 'O=C1N(*)c2ccccc2C1',
 'isoindolinone': 'O=C1NCc2ccccc21',
 'isoindolinone_any': 'O=C1N(*)Cc2ccccc21',
 'phthalimide': 'O=C1N(*)C(=O)c2ccccc21',
 'indole': 'c1ccc2[nH]ccc2c1',
 'indole_any': 'c1ccc2n(*)ccc2c1',
 'cyanophenyl': 'N#Cc1ccccc1',
 'anthranil_amide': 'O=C(N)c1ccccc1N',
 'quinoline': 'c1ccc2ncccc2c1',
}
pp = {k: Chem.MolFromSmarts(v) for k,v in pats.items()}
for fn in sys.argv[1:]:
    rows = list(csv.DictReader(open(fn, encoding='utf-8')))
    print('==', fn, len(rows))
    for r in rows:
        m = Chem.MolFromSmiles(r['SMILES'])
        if m is None: continue
        hits = [k for k,p in pp.items() if m.HasSubstructMatch(p)]
        core = [h for h in hits if h not in ('NMe2_any','NMe2_amine','NMe2_amide')]
        if ('NMe2_any' in hits) or any(h in hits for h in ('oxindole','oxindoleNsub','isoindolinone','isoindolinone_any','phthalimide','cyanophenyl','anthranil_amide')):
            print(r['CID'], r['MolecularFormula'], hits, r['SMILES'][:120])
