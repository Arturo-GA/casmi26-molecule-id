"""Genera candidatas del marco B (acido biliar trihidroxilado + EDC N-acilurea + 2 CO) y alternativas; verifica formula."""
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors as D
# esqueleto colico (3,7,12) y muricolico/hiocolico (3,6,7); X3,X7,X12 = sustituyentes O
cholic = "CC(CCC(=O){acyl})C1CCC2C3C({o7})CC4CC({o3})CCC4(C)C3CC({o12})C12C"
murich = "CC(CCC(=O){acyl})C1CCC2C3C({o7})C({o6})C4CC({o3})CCC4(C)C3CCC12C"
EDC_Et = "N(CC)C(=O)NCCCN(C)C"        # acilo sobre N-etilo
EDC_DM = "N(CCCN(C)C)C(=O)NCC"        # acilo sobre N-dimetilaminopropilo
F = "OC=O"; H = "O"; G = "OC(=O)C=O"
out = []
def add(tag, s):
    m = Chem.MolFromSmiles(s)
    out.append((tag, Chem.MolToSmiles(m), D.CalcMolFormula(m)))
for acyl, at in ((EDC_Et, 'Et'), (EDC_DM, 'DMAP')):
    for free in ('3', '7', '12'):
        o = {k: (H if k == free else F) for k in ('3', '7', '12')}
        add(f'colico_diformil_libre{free}_{at}', cholic.format(acyl=acyl, o3=o['3'], o7=o['7'], o12=o['12']))
for free in ('3', '6', '7'):
    o = {k: (H if k == free else F) for k in ('3', '6', '7')}
    add(f'muricolico_diformil_libre{free}_Et', murich.format(acyl=EDC_Et, o3=o['3'], o6=o['6'], o7=o['7']))
for gly in ('3', '7', '12'):
    o = {k: (G if k == gly else H) for k in ('3', '7', '12')}
    add(f'colico_glioxilil{gly}_Et', cholic.format(acyl=EDC_Et, o3=o['3'], o7=o['7'], o12=o['12']))
# dimetilamida + carbamato DMAPA + 2 formiatos
carb = "OC(=O)NCCCN(C)C"
for c in ('3', '7', '12'):
    o = {k: (carb if k == c else F) for k in ('3', '7', '12')}
    add(f'colico_NMe2_carbamato{c}_diformil', cholic.format(acyl="N(C)C", o3=o['3'], o7=o['7'], o12=o['12']))
for t, s, f in out:
    print(f'{f:<14} {t:<36} {s}')
open('frameB.smi', 'w').write('\n'.join(s for _, s, _ in out) + '\n')
open('frameB_tags.tsv', 'w').write('\n'.join(f'{t}\t{s}\t{f}' for t, s, f in out) + '\n')
