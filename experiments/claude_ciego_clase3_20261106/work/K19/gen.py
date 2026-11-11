from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
import itertools, sys
cores = {
 '3Y7OH':  'CC(CCC(=O)[X])C1CCC2C3C(O)CC4CC([Y])CCC4(C)C3CCC12C',
 '3Y12OH': 'CC(CCC(=O)[X])C1CCC2C3CCC4CC([Y])CCC4(C)C3CC(O)C12C',
 '3Y6OH':  'CC(CCC(=O)[X])C1CCC2C3CC(O)C4CC([Y])CCC4(C)C3CCC12C',
 '7Y3OH':  'CC(CCC(=O)[X])C1CCC2C3C([Y])CC4CC(O)CCC4(C)C3CCC12C',
 '12Y3OH': 'CC(CCC(=O)[X])C1CCC2C3CCC4CC(O)CCC4(C)C3CC([Y])C12C',
}
X = {'Glu':'NC(CCC(=O)O)C(=O)O','GluG':'NC(CCC(=O)OC)C(=O)O','GluA':'NC(CCC(=O)O)C(=O)OC','Aad':'NC(CCCC(=O)O)C(=O)O',
     'Gly':'NCC(=O)O','Ala':'NC(C)C(=O)O','GlyOMe':'NCC(=O)OC','Sar':'N(C)CC(=O)O','bAla':'NCCC(=O)O'}
Y = {'NGly':'NCC(=O)O','NAla':'NC(C)C(=O)O','NSar':'N(C)CC(=O)O','NbAla':'NCCC(=O)O','NGlyOMe':'NCC(=O)OC',
     'OGly':'OC(=O)CN','OAla':'OC(=O)C(C)N','ObAla':'OC(=O)CCN','OSar':'OC(=O)CNC',
     'NGlu':'NC(CCC(=O)O)C(=O)O','NGluG':'NC(CCC(=O)OC)C(=O)O','NGluA':'NC(CCC(=O)O)C(=O)OC','NAad':'NC(CCCC(=O)O)C(=O)O',
     'NThrOAc':'NC(C(C)OC(C)=O)C(=O)O','NMeGlu':'N(C)C(CCC(=O)O)C(=O)O'}
out = []
for (cn, c), (xn, x), (yn, y) in itertools.product(cores.items(), X.items(), Y.items()):
    smi = c.replace('[X]', x).replace('[Y]', y)
    m = Chem.MolFromSmiles(smi)
    if m is None: continue
    if CalcMolFormula(m) != 'C32H52N2O8': continue
    out.append((f'{cn}|X={xn}|Y={yn}', Chem.MolToSmiles(m)))
for n, s in out:
    print(n + '\t' + s)
