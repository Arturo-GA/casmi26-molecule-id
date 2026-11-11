from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
cores = {
 "K1_3oxo12OH": "CC(CCC(=O)X)C1CCC2C3CCC4CC(=O)CCC4(C)C3CC(O)C12C",
 "K2_7oxo3OH":  "CC(CCC(=O)X)C1CCC2C3C(=O)CC4CC(O)CCC4(C)C3CCC12C",
 "K3_3oxo7OH":  "CC(CCC(=O)X)C1CCC2C3C(O)CC4CC(=O)CCC4(C)C3CCC12C",
 "K4_12oxo3OH": "CC(CCC(=O)X)C1CCC2C3CCC4CC(O)CCC4(C)C3CC(=O)C12C",
 "K5_6oxo3OH":  "CC(CCC(=O)X)C1CCC2C3CC(=O)C4CC(O)CCC4(C)C3CCC12C",
 "K6_3oxo6OH":  "CC(CCC(=O)X)C1CCC2C3CC(O)C4CC(=O)CCC4(C)C3CCC12C",
}
units = {
 "U1_6oxoPip_imide": "N9C(C(=O)O)CCCC9=O",
 "U2_4oxoPip": "N9CCC(=O)CC9C(=O)O",
 "U3_5oxoPip": "N9CC(=O)CCC9C(=O)O",
 "U4_3oxoPip": "N9CCCC(=O)C9C(=O)O",
 "U5_3MepGlu_imide": "N9C(C(=O)O)C(C)CC9=O",
 "U6_4MepGlu_imide": "N9C(C(=O)O)CC(C)C9=O",
 "U7_oxopyrrolidinylacetic_imide": "N9C(CC(=O)O)CCC9=O",
 "U10_4oxonipecotic": "N9CCC(=O)C(C(=O)O)C9",
}
out = []
for kn, ks in cores.items():
    for un, us in units.items():
        smi = ks.replace("X", us)
        m = Chem.MolFromSmiles(smi)
        assert m is not None, smi
        out.append((kn+"|"+un, Chem.MolToSmiles(m), CalcMolFormula(m)))
# (A) family: Aad amide with C24H36O3 cores
A = {"J1_3oxoD4": "CC(CCC(=O)X)C1CCC2C3CCC4=CC(=O)CCC4(C)C3CCC12C"}
for kn, ks in A.items():
    for un, us in {"U8_Aad": "NC(CCCC(=O)O)C(=O)O", "U9_4MeGlu": "NC(CC(C)C(=O)O)C(=O)O", "U11_NMeGlu": "N(C)C(CCC(=O)O)C(=O)O"}.items():
        smi = ks.replace("X", us); m = Chem.MolFromSmiles(smi)
        out.append((kn+"|"+un, Chem.MolToSmiles(m), CalcMolFormula(m)))
with open(r"C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/work/K04/cands1.txt","w") as f:
    for n,s,fm in out:
        f.write(s+"\n")
for n,s,fm in out: print(fm, n, s)
