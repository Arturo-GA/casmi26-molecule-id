from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
K = {
 "K1": "CC(CCC(=O)X)C1CCC2C3CCC4CC(=O)CCC4(C)C3CC(O)C12C",
 "K2": "CC(CCC(=O)X)C1CCC2C3C(=O)CC4CC(O)CCC4(C)C3CCC12C",
 "K3": "CC(CCC(=O)X)C1CCC2C3C(O)CC4CC(=O)CCC4(C)C3CCC12C",
 "K4": "CC(CCC(=O)X)C1CCC2C3CCC4CC(O)CCC4(C)C3CC(=O)C12C",
 "K5": "CC(CCC(=O)X)C1CCC2C3CC(=O)C4CC(O)CCC4(C)C3CCC12C",
 "K6": "CC(CCC(=O)X)C1CCC2C3CC(O)C4CC(=O)CCC4(C)C3CCC12C",
 "J1": "CC(CCC(=O)X)C1CCC2C3CCC4=CC(=O)CCC4(C)C3CCC12C",
}
U = {
 "U1": "N9C(C(=O)O)CCCC9=O",
 "U2": "N9CCC(=O)CC9C(=O)O",
 "U3": "N9CC(=O)CCC9C(=O)O",
 "U4": "N9CCCC(=O)C9C(=O)O",
 "U5": "N9C(C(=O)O)C(C)CC9=O",
 "U6": "N9C(C(=O)O)CC(C)C9=O",
 "U7": "N9C(CC(=O)O)CCC9=O",
 "U10": "N9CCC(=O)C(C(=O)O)C9",
 "Aad": "NC(CCCC(=O)O)C(=O)O",
 "4MeGlu": "NC(CC(C)C(=O)O)C(=O)O",
 "NMeGlu": "N(C)C(CCC(=O)O)C(=O)O",
 "3MeGlu": "NC(C(C)CC(=O)O)C(=O)O",
}
order = ["K1U2","K1U1","K3U2","K3U1","K2U2","K2U1","J1Aad","K1U3","K6U2","K6U1","K5U2","K5U1","K1U6","K1U7","K1U5","K3U3","K4U2","K4U1","K2U3","J14MeGlu","J1NMeGlu","K1U10","K1U4","K3U6","J13MeGlu"]
out=[]
for code in order:
    k = code[:2]; u = code[2:]
    smi = K[k].replace("X", U[u])
    m = Chem.MolFromSmiles(smi)
    out.append((code, Chem.MolToSmiles(m), CalcMolFormula(m)))
with open(r"C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/work/K04/final25.txt","w") as f:
    for c,s,fm in out: f.write(s+"\n")
for i,(c,s,fm) in enumerate(out,1): print(i, c, fm, s)
