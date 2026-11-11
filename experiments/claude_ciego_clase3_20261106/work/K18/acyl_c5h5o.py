"""Find train identities containing an amide whose acyl fragment is exactly C5H5O (any isomer),
and print their [M+H]+ top-16 peaks with flags for K18-relevant ions."""
import json
from pathlib import Path
import numpy as np, pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
RDLogger.DisableLog('rdApp.*')

D = Path(__file__).resolve().parents[2] / 'tools' / 'analog_index'
ids = pd.read_parquet(D / 'identities.parquet')
man = json.loads((D / 'manifest.json').read_text())
inv_lib = {v: k for k, v in man['libs'].items()}
ident = np.asarray(np.load(D / 'ident.npy', mmap_mode='r'))
adduct = np.asarray(np.load(D / 'adduct.npy', mmap_mode='r'))
lib = np.load(D / 'lib.npy', mmap_mode='r')
MZ = np.load(D / 'mz.npy', mmap_mode='r')
W = np.load(D / 'w.npy', mmap_mode='r')

amide = Chem.MolFromSmarts('[CX3;!R](=O)[NX3]')
hits = []
for i, (smi, mm) in enumerate(zip(ids.smiles, ids.mono_mass)):
    if mm > 650 or 'N' not in smi:
        continue
    m = Chem.MolFromSmiles(smi)
    if m is None:
        continue
    for c, o, n in m.GetSubstructMatches(amide):
        b = m.GetBondBetweenAtoms(c, n)
        frag = Chem.FragmentOnBonds(m, [b.GetIdx()], addDummies=False)
        parts = Chem.GetMolFrags(frag, asMols=True, sanitizeFrags=False)
        amap = Chem.GetMolFrags(frag, asMols=False, sanitizeFrags=False)
        for pm, atoms in zip(parts, amap):
            if c in atoms:
                try:
                    pm.UpdatePropertyCache(strict=False)
                    f = CalcMolFormula(pm)
                except Exception:
                    f = ''
                # acyl fragment as radical: C5H5O
                if f in ('C5H5O', 'C5H6O'):
                    hits.append((i, Chem.MolToSmiles(pm)))

print(len(hits), 'amide hits with C5H5O acyl')
want = {'acylNH3_98.0600': 98.0600, 'acylium_81.0335': 81.0335, 'C4H5_53.0386': 53.0386, 'C6H9_81.0699': 81.0699,
        'C5H8N_82.0651': 82.0651, 'C5H6N_80.0495': 80.0495, 'C3H3O_55.0178': 55.0178}
seen = set()
for i, acyl in hits:
    if i in seen:
        continue
    seen.add(i)
    r = ids.iloc[i]
    rows = np.flatnonzero((ident == i) & (adduct == 0))
    print(f'-- {r.formula} {r.smiles}  acyl={acyl} n[M+H]={len(rows)}')
    for row in rows[:3]:
        mz = np.asarray(MZ[row], float); w = np.asarray(W[row], float) ** 2
        k = mz > 0; mz, w = mz[k], w[k]
        if not len(w):
            continue
        w = w / w.max(); o = np.argsort(-w)
        fl = ' '.join(f'{k.split("_")[0]}' for k, v in want.items() if (np.abs(mz - v) < 0.006).any())
        print(f'   {inv_lib.get(int(lib[row]))} | ' + ' '.join(f'{mz[j]:.4f}:{w[j]:.2f}' for j in o) + f'  [{fl}]')
