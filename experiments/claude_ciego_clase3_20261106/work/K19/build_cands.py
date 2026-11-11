from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
cores = {
 '3X_12OH': 'CC(CCC(=O)[Y])C1CCC2C3CCC4CC([X])CCC4(C)C3CC(O)C12C',
 '3X_7OH':  'CC(CCC(=O)[Y])C1CCC2C3C(O)CC4CC([X])CCC4(C)C3CCC12C',
 '3X_6OH':  'CC(CCC(=O)[Y])C1CCC2C3CC(O)C4CC([X])CCC4(C)C3CCC12C',
 '7X_3OH':  'CC(CCC(=O)[Y])C1CCC2C3C([X])CC4CC(O)CCC4(C)C3CCC12C',
 '12X_3OH': 'CC(CCC(=O)[Y])C1CCC2C3CCC4CC(O)CCC4(C)C3CC([X])C12C',
 '3OH_12OH': 'CC(CCC(=O)[Y])C1CCC2C3CCC4CC(O)CCC4(C)C3CC(O)C12C',
 '3OH_7OH':  'CC(CCC(=O)[Y])C1CCC2C3C(O)CC4CC(O)CCC4(C)C3CCC12C',
}
X = {'Ala': 'NC(C)C(=O)O', 'Gly': 'NCC(=O)O', 'GlyOMe': 'NCC(=O)OC', 'bAla': 'NCCC(=O)O', 'Sar': 'N(C)CC(=O)O',
     'AlaEster': 'OC(=O)C(C)N', 'GlyEster': 'OC(=O)CN', 'Glu': 'NC(CCC(=O)O)C(=O)O', 'Aad': 'NC(CCCC(=O)O)C(=O)O',
     'GluOMe': 'NC(CCC(=O)OC)C(=O)O'}
Y = {'Glu': 'NC(CCC(=O)O)C(=O)O', 'GluGOMe': 'NC(CCC(=O)OC)C(=O)O', 'GluAOMe': 'NC(CCC(=O)O)C(=O)OC', 'Aad': 'NC(CCCC(=O)O)C(=O)O',
     'Gly': 'NCC(=O)O', 'Ala': 'NC(C)C(=O)O', 'GluAla': 'NC(CCC(=O)O)C(=O)NC(C)C(=O)O', 'GluOMeGly': 'NC(CCC(=O)OC)C(=O)NCC(=O)O',
     'gGluAla': 'NC(C(=O)O)CCC(=O)NC(C)C(=O)O'}
plan = [
 ('3X_12OH','Ala','Glu'), ('3X_12OH','Gly','GluGOMe'), ('3X_7OH','Ala','Glu'), ('3X_7OH','Gly','GluGOMe'),
 ('3X_12OH','bAla','Glu'), ('3X_12OH','Sar','Glu'), ('3X_12OH','GlyOMe','Glu'), ('3X_12OH','Gly','GluAOMe'),
 ('3X_6OH','Ala','Glu'), ('3X_7OH','bAla','Glu'), ('3X_7OH','GlyOMe','Glu'), ('12X_3OH','Ala','Glu'),
 ('7X_3OH','Ala','Glu'), ('3X_12OH','AlaEster','Glu'), ('3X_7OH','Sar','Glu'), ('3X_12OH','Gly','Aad'),
 ('3X_7OH','Gly','GluAOMe'), ('3X_6OH','Gly','GluGOMe'), ('3OH_12OH',None,'GluAla'), ('3OH_7OH',None,'GluAla'),
 ('3X_12OH','Glu','Ala'), ('3X_7OH','Glu','Ala'), ('12X_3OH','Gly','GluGOMe'), ('3OH_12OH',None,'GluOMeGly'),
 ('3X_7OH','Aad','Gly'), ('3X_7OH','Gly','Aad'), ('3X_7OH','AlaEster','Glu'), ('7X_3OH','Gly','GluGOMe'), ('3OH_12OH',None,'gGluAla'),
]
import sys
sys.path.insert(0, r"C:/Kaggle/CASMI 2026/experiments/r10_r8_confirmation_0479_gpu/upload")
out = []
for core, x, y in plan:
    s = cores[core].replace('[Y]', Y[y])
    s = s.replace('[X]', X[x]) if x else s
    m = Chem.MolFromSmiles(s)
    smi = Chem.MolToSmiles(m)
    out.append((core, x, y, CalcMolFormula(m), smi))
    print(core, x, y, CalcMolFormula(m), smi)
open('cands.txt', 'w').write('\n'.join(o[4] for o in out) + '\n')
