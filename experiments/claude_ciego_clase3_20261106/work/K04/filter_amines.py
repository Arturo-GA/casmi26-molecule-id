import csv
from rdkit import Chem
from rdkit import RDLogger; RDLogger.DisableLog("rdApp.*")
p = r"C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/work/K04/pubchem_C6H9NO3.csv"
rows = list(csv.DictReader(open(p, encoding="utf-8")))
cooh = Chem.MolFromSmarts("[CX3](=O)[OX2H1]")
nh_amine = Chem.MolFromSmarts("[NX3;H2,H1;!$(N-C=[O,S,N]);!$(N-[#7,#8]);!$(N-a)]")
nh_lactam = Chem.MolFromSmarts("[NX3;H1;R]C(=O)")
out=[]
for r in rows:
    m = Chem.MolFromSmiles(r["SMILES"])
    if m is None or len(Chem.GetMolFrags(m))>1: continue
    if not m.HasSubstructMatch(cooh): continue
    typ = "amine" if m.HasSubstructMatch(nh_amine) else ("lactamNH" if m.HasSubstructMatch(nh_lactam) else None)
    if typ is None: continue
    pat = int(float(r["PatentCount"] or 0)); lit = int(float(r["LiteratureCount"] or 0))
    out.append((pat+lit*5, typ, pat, lit, r["Title"][:50], r["SMILES"]))
out.sort(key=lambda t:-t[0])
for t in out[:70]: print(t[1], t[2], t[3], t[4], "|", t[5])
print(len(out))
