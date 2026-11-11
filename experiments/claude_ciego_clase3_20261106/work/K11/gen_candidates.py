"""Generate candidate structures for K11 (C31H36N4O2) under several topologies.
T2a: N,N'-methylene-bis(N-acyl tryptamine) aminal, acyl C5H7O
T1 : Ugi-type bis-amide (amine = tryptamine, isocyanide = 2-(indol-3-yl)ethyl), ketone/aldehyde + acid
T3 : C-bridged retro-Michael dimers (3,3'-methylene-bis-lactams, 2,4-disubstituted glutaramides)
T4 : cycloadducts (Diels-Alder / [2+2]) of N-acyl tryptamines
"""
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
TRP = 'CCc1c[nH]c2ccccc12'  # 2-(indol-3-yl)ethyl attached via first C
ACYL5 = {  # acyl R-C(=O)- with R = C4H7
    'senecioyl': 'CC(C)=CC(=O)',
    'tigloyl': 'C/C=C(\\C)C(=O)',
    'pent2enoyl': 'CC/C=C/C(=O)',
    'pent3enoyl': 'C/C=C/CC(=O)',
    'pent4enoyl': 'C=CCCC(=O)',
    '3Me-but3enoyl': 'C=C(C)CC(=O)',
    '2Me-but3enoyl': 'C=CC(C)C(=O)',
    '2-methylenebutanoyl': 'C=C(CC)C(=O)',
    'cyclobutanecarbonyl': 'O=C(C1CCC1)',
    'cyclopropylacetyl': 'O=C(CC1CC1)',
    '1Me-cPr-carbonyl': 'O=C(C1(C)CC1)',
    '2Me-cPr-carbonyl': 'O=C(C1CC1C)',
}
def acyl_N(acyl, nsub):
    # build R-C(=O)-N(...) ; acyl strings either end with C(=O) or start with O=C(R)
    if acyl.startswith('O=C('):
        return acyl + nsub  # O=C(R)N...
    return acyl + nsub
cands = []
# T2a aminal: R-CO-N(TRP)-CH2-N(TRP)-CO-R
for k, a in ACYL5.items():
    s = acyl_N(a, f'N({TRP})CN({TRP})') + ('C(=O)' + a[:-6] if not a.startswith('O=C(') else '')
    # simpler: assemble explicitly
for k, a in ACYL5.items():
    if a.startswith('O=C('):
        R = a[4:-1]
        smi = f'O=C({R})N({TRP})CN({TRP})C(=O){R}'
    else:
        R = a[:-len('C(=O)')]
        smi = f'{R}C(=O)N({TRP})CN({TRP})C(=O){R}'
    cands.append(('T2a_aminal_' + k, smi))
# T1 Ugi with cyclopentanone + C5 acid
for k, a in ACYL5.items():
    if a.startswith('O=C('):
        R = a[4:-1]; acyl = f'C(=O){R}'
    else:
        R = a[:-len('C(=O)')]; acyl = f'C(=O){R}'
    smi = f'O=C(N{TRP})C1(N({TRP}){acyl})CCCC1'
    cands.append(('T1_ugi_cyclopentanone_' + k, smi))
# T1 Ugi with butan-2-one / isobutyraldehyde + C6 acids
ACYL6 = {
    'sorbyl': 'C/C=C/C=C/C(=O)',
    'cyclopent1enecarbonyl': 'O=C(C1=CCCC1)',
    'cyclopent3enecarbonyl': 'O=C(C1CC=CC1)',
    'bcp-carbonyl': 'O=C(C12CC(C1)C2)',
}
for k, a in ACYL6.items():
    if a.startswith('O=C('):
        R = a[4:-1]
    else:
        R = a[:-len('C(=O)')]
    cands.append(('T1_ugi_butanone_' + k, f'O=C(N{TRP})C(C)(CC)N({TRP})C(=O){R}'))
    cands.append(('T1_ugi_isobutyraldehyde_' + k, f'O=C(N{TRP})C(C(C)C)N({TRP})C(=O){R}'))
# T1 with other C5H8O carbonyls + C5 acids (cyclobutanecarbonyl / senecioyl)
for k in ['cyclobutanecarbonyl', 'senecioyl', 'tigloyl']:
    a = ACYL5[k]
    R = a[4:-1] if a.startswith('O=C(') else a[:-len('C(=O)')]
    cands.append(('T1_ugi_cPrMeketone_' + k, f'O=C(N{TRP})C(C)(C1CC1)N({TRP})C(=O){R}'))
    cands.append(('T1_ugi_cBu-CHO_' + k, f'O=C(N{TRP})C(C1CCC1)N({TRP})C(=O){R}'))
# T3 C-bridged
cands.append(('T3_bislactam_piperidinone', f'O=C1N({TRP})CCCC1CC1CCCN({TRP})C1=O'))
cands.append(('T3_bislactam_5Me-pyrrolidinone', f'CC1CC(CC2CC(C)N({TRP})C2=O)C(=O)N1{TRP}'))
cands.append(('T3_glutaramide_dicPr', f'O=C(N{TRP})C(CC(C(=O)N{TRP})C1CC1)C1CC1'))
cands.append(('T3_glutaramide_diallyl', f'O=C(N{TRP})C(CC=C)CC(CC=C)C(=O)N{TRP}'))
# T6 aza-Michael N-CH2-Calpha
cands.append(('T6_azaMichael_cPrAc', f'O=C(CC1CC1)N({TRP})CC(C1CC1)C(=O)N{TRP}'))
# T4 Diels-Alder: sorbamide diene + C5 enamide dienophiles
# sorbamide: C/C=C/C=C/C(=O)N-TRP ; DA with tiglamide -> cyclohexene
cands.append(('T4_DA_sorbyl_tigloyl', f'CC1C=CC(C(=O)N{TRP})C(C)(C(=O)N{TRP})C1C'))
cands.append(('T4_DA_sorbyl_senecioyl', f'CC1C=CC(C(=O)N{TRP})C(C(=O)N{TRP})C1(C)C'))
cands.append(('T4_DA_sorbyl_pent2enoyl', f'CC1C=CC(C(=O)N{TRP})C(C(=O)N{TRP})C1CC'))
cands.append(('T4_22_sorbyl_senecioyl', f'C/C=C/C1C(C(=O)N{TRP})C(C(=O)N{TRP})C1(C)C'))
cands.append(('T4_22_sorbyl_tigloyl', f'C/C=C/C1C(C(=O)N{TRP})C(C)(C(=O)N{TRP})C1C'))
# U: PubChem naphthylurea and aminal bis-urea
cands.append(('U_CID264896', 'CCCC(C(CC)CNC(=O)NC1=CC=CC2=CC=CC=C21)N(C)C(=O)NC3=CC=CC4=CC=CC=C43'))
cands.append(('U_aminal_bisurea', 'CCCCN(CN(CCCC)C(=O)Nc1cccc2ccccc12)C(=O)Nc1cccc2ccccc12'))
ok = []
for name, smi in cands:
    m = Chem.MolFromSmiles(smi)
    if m is None:
        print('BAD', name, smi); continue
    f = CalcMolFormula(m)
    flag = '' if f == 'C31H36N4O2' else '  <-- formula mismatch'
    print(f'{name:40s} {f} {Chem.MolToSmiles(m)}{flag}')
    if not flag:
        ok.append(Chem.MolToSmiles(m))
with open('cands_all.txt', 'w') as fh:
    fh.write('\n'.join(ok) + '\n')
print(len(ok), 'written')
