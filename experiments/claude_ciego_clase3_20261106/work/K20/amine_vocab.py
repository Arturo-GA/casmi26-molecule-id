import pandas as pd, collections
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors as D
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')
d = pd.read_parquet(r'C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/tools/analog_index/identities.parquet')
core = Chem.MolFromSmarts('[CH3][CH]([CH2][CH2]C(=O)[#7])C1CCC2C3CCC4CCCCC4([CH3])C3CCC12[CH3]')
core_any = Chem.MolFromSmarts('C1CCC2C3CCC4CCCCC4([CH3])C3CCC12[CH3]')
amide = Chem.MolFromSmarts('[CH2][CH2]C(=O)[#7]')
amines = collections.Counter(); ex = {}
c3 = collections.Counter(); exc3 = {}
sulf = []
for s, f, m in zip(d.smiles, d.formula, d.mono_mass):
    if m < 350 or m > 1200: continue
    mol = Chem.MolFromSmiles(s)
    if mol is None or not mol.HasSubstructMatch(core_any): continue
    if 'S' in f and ('OS(=O)(=O)' in s or 'S(=O)(=O)O' in s):
        sulf.append((round(m,4), f, s))
    mt = mol.GetSubstructMatch(core)
    if mt:
        # amide C index = mt[4], N = mt[6]
        cidx, nidx = mt[4], mt[6]
        b = mol.GetBondBetweenAtoms(cidx, nidx)
        fr = Chem.FragmentOnBonds(mol, [b.GetIdx()], addDummies=False)
        frags = Chem.GetMolFrags(fr, asMols=True)
        for fm in frags:
            if fm.HasSubstructMatch(Chem.MolFromSmarts('[#7]')) and fm.GetNumAtoms() < 30 and not fm.HasSubstructMatch(core_any):
                smi = Chem.MolToSmiles(fm)
                amines[smi] += 1; ex.setdefault(smi, s)
print('distinct amine parts', len(amines))
for k, v in sorted(amines.items(), key=lambda kv: (Chem.MolFromSmiles(kv[0]).GetNumAtoms() if Chem.MolFromSmiles(kv[0]) else 0, kv[0])):
    mm = Chem.MolFromSmiles(k)
    print(v, k, D.CalcMolFormula(mm) if mm else '?')
print('== sulfated/sulfonated steroid', len(sulf))
for x in sorted(sulf): print('  ', x)
