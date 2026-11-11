from rdkit import Chem
from rdkit.Chem import rdMolDescriptors as D
# steroid acid cores written as acyl attachment "X" placeholder, side chain C24 acid -> acyl
cores = {
 '3S7OH': 'CC(CCC(=O)X)C1CCC2C3C(O)CC4CC(OS(=O)(=O)O)CCC4(C)C3CCC12C',
 '3S12OH': 'CC(CCC(=O)X)C1CCC2C3CCC4CC(OS(=O)(=O)O)CCC4(C)C3CC(O)C12C',
 '3S6OH': 'CC(CCC(=O)X)C1CCC2C3CC(O)C4CC(OS(=O)(=O)O)CCC4(C)C3CCC12C',
 '7S3OH': 'CC(CCC(=O)X)C1CCC2C3C(OS(=O)(=O)O)CC4CC(O)CCC4(C)C3CCC12C',
 '12S3OH': 'CC(CCC(=O)X)C1CCC2C3CCC4CC(O)CCC4(C)C3CC(OS(=O)(=O)O)C12C',
 '6S3OH': 'CC(CCC(=O)X)C1CCC2C3CC(OS(=O)(=O)O)C4CC(O)CCC4(C)C3CCC12C',
 '7S12OH': 'CC(CCC(=O)X)C1CCC2C3C(OS(=O)(=O)O)CC4CCCCC4(C)C3CC(O)C12C',
 '12S7OH': 'CC(CCC(=O)X)C1CCC2C3C(O)CC4CCCCC4(C)C3CC(OS(=O)(=O)O)C12C',
 '3S15OH': 'CC(CCC(=O)X)C1CC(O)C2C3CCC4CC(OS(=O)(=O)O)CCC4(C)C3CCC12C',
 '3S1OH': 'CC(CCC(=O)X)C1CCC2C3CCC4CC(OS(=O)(=O)O)CC(O)C4(C)C3CCC12C',
}
groups = {
 'acylureaDMAP': 'N(CCCN(C)C)C(=O)NCC',
 'acylureaEt': 'N(CC)C(=O)NCCCN(C)C',
 'Oacylisourea': 'OC(=NCC)NCCCN(C)C',
 'Q_carbamoylethylDMAP': 'N(CCC(N)=O)CCCN(C)C',
 'B_quat_acrylamide': 'NCCC[N+](C)(C)CCC(N)=O',
 'A_AlaDMAPA': 'NC(C)C(=O)NCCCN(C)C',
 'A2_bAlaDMAPA': 'NCCC(=O)NCCCN(C)C',
 'Lys_NMe2_amide': 'NC(CCCCN(C)C)C(N)=O',
}
out = []
for cn, c in cores.items():
    for gn, g in groups.items():
        smi = c.replace('X', g)
        if gn == 'B_quat_acrylamide':
            smi = smi.replace('OS(=O)(=O)O', 'OS(=O)(=O)[O-]')
        m = Chem.MolFromSmiles(smi)
        out.append((cn, gn, Chem.MolToSmiles(m), D.CalcMolFormula(m), round(D.CalcExactMolWt(m), 4)))
for o in out:
    print('\t'.join(map(str, o)))
