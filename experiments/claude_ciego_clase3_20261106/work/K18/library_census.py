"""Census of enveda-180 library building blocks relevant to K18:
 - amine fragments of N-acyl alpha-amino acid ethyl esters (which amino acid esters exist)
 - acyl fragments that are small unsaturated C4-C6 acyls (alkynoyl, dienoyl, cycloalkenoyl...)
Reads only tools/analog_index."""
import json, collections
from pathlib import Path
import numpy as np, pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
RDLogger.DisableLog('rdApp.*')

D = Path(__file__).resolve().parents[2] / 'tools' / 'analog_index'
ids = pd.read_parquet(D / 'identities.parquet')
man = json.loads((D / 'manifest.json').read_text())
lib_code = man['libs']['enveda-180']
ident = np.asarray(np.load(D / 'ident.npy', mmap_mode='r'))
lib = np.asarray(np.load(D / 'lib.npy', mmap_mode='r'))
env_ids = np.unique(ident[lib == lib_code])
print('enveda-180 identities:', len(env_ids))

amide = Chem.MolFromSmarts('[CX3;!R](=O)[NX3H1][CX4;!R]C(=O)O[CH2][CH3]')
amide_any = Chem.MolFromSmarts('[CX3;!R](=O)[NX3]')
aa_counter = collections.Counter(); aa_examples = {}
acyl_counter = collections.Counter(); acyl_examples = {}
for i in env_ids:
    smi = ids.smiles.iloc[int(i)]
    m = Chem.MolFromSmiles(smi)
    if m is None:
        continue
    for match in m.GetSubstructMatches(amide):
        c, o, n = match[0], match[1], match[2]
        b = m.GetBondBetweenAtoms(c, n)
        fr = Chem.FragmentOnBonds(m, [b.GetIdx()], dummyLabels=[(1, 1)])
        parts = Chem.GetMolFrags(fr, asMols=True)
        for p in parts:
            s = Chem.MolToSmiles(p)
            if 'OCC' in s and p.HasSubstructMatch(Chem.MolFromSmarts('[NX3H1]([#0])[CX4]C(=O)OCC')):
                aa_counter[s] += 1; aa_examples.setdefault(s, smi)
    # small acyl census (any amide)
    for c, o, n in m.GetSubstructMatches(amide_any):
        b = m.GetBondBetweenAtoms(c, n)
        fr = Chem.FragmentOnBonds(m, [b.GetIdx()], dummyLabels=[(1, 1)])
        for p in Chem.GetMolFrags(fr, asMols=True):
            if not any(a.GetAtomicNum() == 0 for a in p.GetAtoms()):
                continue
            heavy = [a for a in p.GetAtoms() if a.GetAtomicNum() > 1]
            elems = collections.Counter(a.GetSymbol() for a in heavy if a.GetAtomicNum() > 0)
            # acyl side contains the carbonyl O only
            if set(elems) <= {'C', 'O'} and elems.get('O', 0) == 1 and 3 <= elems.get('C', 0) <= 7:
                s = Chem.MolToSmiles(p)
                if s.startswith('[1*]C(=O)') or 'C(=O)[1*]' in s or '[1*]C(' in s or 'C(=O)' in s:
                    acyl_counter[s] += 1; acyl_examples.setdefault(s, smi)

print('\n== amino acid ethyl ester amine fragments (N-acyl, secondary amide) in enveda-180')
for s, n in aa_counter.most_common(60):
    print(f'{n:4d}  {s:40s}  e.g. {aa_examples[s]}')
print('\n== small C3-C7 hydrocarbon acyl fragments (one O) in enveda-180 amides')
for s, n in acyl_counter.most_common(80):
    print(f'{n:4d}  {s:40s}  e.g. {acyl_examples[s]}')
print('== all C5 acyl fragments (any count)')
for s, n in acyl_counter.most_common():
    mm = Chem.MolFromSmiles(s)
    nc = sum(1 for a in mm.GetAtoms() if a.GetSymbol() == 'C')
    if nc == 5:
        f = CalcMolFormula(mm)
        print(f'{n:4d}  {f:10s} {s:40s}  e.g. {acyl_examples[s]}')
