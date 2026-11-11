import pandas as pd, sys
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors as D
sys.path.insert(0, r"C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/tools")
df = pd.read_csv('pubchem_C12H15NO_all.csv')
keys = dict(zip(df.key, zip(df.CID, df['pop'], df.Title)))
H = {
 'b-lactam 3-Me-1-phenethyl': 'CC1CN(CCc2ccccc2)C1=O',
 'b-lactam 3-Me-1-(1-phenylethyl)': 'CC1CN(C(C)c2ccccc2)C1=O',
 'b-lactam 3-Me-1-(4-MeBn)': 'CC1CN(Cc2ccc(C)cc2)C1=O',
 'b-lactam 3-Me-1-(3-MeBn)': 'CC1CN(Cc2cccc(C)c2)C1=O',
 'b-lactam 3-Me-1-(2-MeBn)': 'CC1CN(Cc2ccccc2C)C1=O',
 'b-lactam 3-Me-1-(2,6-xylyl)': 'CC1CN(c2c(C)cccc2C)C1=O',
 'b-lactam 3-Me-1-(4-Et-Ph)': 'CC1CN(c2ccc(CC)cc2)C1=O',
 'propanoyl-3-Ph-azetidine': 'CCC(=O)N1CC(c2ccccc2)C1',
 'propanoyl-2-Ph-azetidine': 'CCC(=O)N1CCC1c1ccccc1',
 'propanoyl-THIQ': 'CCC(=O)N1CCc2ccccc2C1',
 'propanoyl-isoindoline-1-Me': 'CCC(=O)N1Cc2ccccc2C1C',
 'propanoyl-5-Me-isoindoline': 'CCC(=O)N1Cc2ccc(C)cc2C1',
 'propanoyl-2-Ph-aziridine-2-Me': 'CCC(=O)N1CC1(C)c1ccccc1',
 'propanoyl-2-benzylaziridine': 'CCC(=O)N1CC1Cc1ccccc1',
 'N-allyl-N-Ph-propanamide': 'CCC(=O)N(CC=C)c1ccccc1',
 'N-cPr-N-Ph-propanamide': 'CCC(=O)N(C1CC1)c1ccccc1',
 'propanoyl-THQ': 'CCC(=O)N1CCCc2ccccc21',
 'propanoyl-2-Me-indoline': 'CCC(=O)N1C(C)Cc2ccccc21',
 'N-indan-2-yl-propanamide': 'CCC(=O)NC1Cc2ccccc2C1',
 'N-indan-1-yl-propanamide': 'CCC(=O)NC1CCc2ccccc21',
 'N-cinnamyl-propanamide': 'CCC(=O)NC/C=C/c1ccccc1',
 'N-(2-Ph-cPr)-propanamide': 'CCC(=O)NC1CC1c1ccccc1',
 '1-phenethyl-pyrrolidin-3-one': 'O=C1CCN(CCc2ccccc2)C1',
 '1-phenethyl-pyrrolidin-2-one': 'O=C1CCCN1CCc1ccccc1',
 '2-Me-1-phenethyl-azetidin-3-one': 'CC1N(CCc2ccccc2)CC1=O',
 '1-phenethyl-azetidine-3-carbaldehyde': 'O=CC1CN(CCc2ccccc2)C1',
 '1-phenethyl-azetidine-2-carbaldehyde': 'O=CC1CCN1CCc1ccccc1',
 'N-Me-N-phenethyl-acrylamide': 'C=CC(=O)N(C)CCc1ccccc1',
 '4-phenethyl-3,4-dihydro-2H-1,4-oxazine': 'C1=COCCN1CCc1ccccc1',
 '2-phenethyl-3,6-dihydro-2H-1,2-oxazine': 'C1=CCN(CCc2ccccc2)OC1',
 '5-phenethyl-2-oxa-5-azabicyclo[2.1.1]hexane': 'C1OC2CN(CCc3ccccc3)C12',
 '1-(1-phenylethyl)pyrrolidin-3-one': 'CC(c1ccccc1)N1CCC(=O)C1',
 '1-(4-MeBn)pyrrolidin-3-one': 'Cc1ccc(CN2CCC(=O)C2)cc1',
 '2-(oxetan-3-yl)-THIQ': 'C1OCC1N1CCc2ccccc2C1',
}
for k, s in H.items():
    m = Chem.MolFromSmiles(s)
    key = Chem.MolToInchiKey(m)[:14]
    hit = keys.get(key)
    print(f'{k:40s} {D.CalcMolFormula(m):10s} {key} {"PubChem CID %s pop %s" % (hit[0], hit[1]) if hit else "NOT in PubChem C12H15NO list"}')
