"""Train spectra lookup for substituted piperidine classes (any formula, mass window); reports 84/56 share."""
import sys, json
import numpy as np, pandas as pd
from rdkit import Chem
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')
IX = r'C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/tools/analog_index/'
ids = pd.read_parquet(IX + 'identities.parquet')
man = json.load(open(IX + 'manifest.json'))
inv_lib = {v: k for k, v in man['libs'].items()}
lo, hi = float(sys.argv[1]), float(sys.argv[2])
cls = sys.argv[3]
nshow = int(sys.argv[4]) if len(sys.argv) > 4 else 2
maxid = int(sys.argv[5]) if len(sys.argv) > 5 else 30
P = {
 'pip2_benzylic': '[NX3;H1;r6;!$(N-C=O)]1[CX4;H1;r6]([CX4;!R]c)[CH2][CH2][CH2][CH2]1',
 'pip2_benzylic_ring': '[NX3;H1;r6;!$(N-C=O)]1[CX4;H1;r6]([CX4;!r6]c)[CH2][CH2][CH2][CH2]1',
 'pip2_aryl': '[NX3;H1;r6;!$(N-C=O)]1[CX4;H1;r6](c)[CH2][CH2][CH2][CH2]1',
 'pip3_aryl': '[NX3;H1;r6;!$(N-C=O)]1[CH2][CX4;H1;r6](c)[CH2][CH2][CH2]1',
 'pip4_aryl': '[NX3;H1;r6;!$(N-C=O)]1[CH2][CH2][CX4;H1;r6](c)[CH2][CH2]1',
 'pip4_benzyl': '[NX3;H1;r6;!$(N-C=O)]1[CH2][CH2][CX4;H1;r6]([CH2;!R]c)[CH2][CH2]1',
 'pip3_benzyl': '[NX3;H1;r6;!$(N-C=O)]1[CH2][CX4;H1;r6]([CH2;!R]c)[CH2][CH2][CH2]1',
 'pip2_phenethyl': '[NX3;H1;r6;!$(N-C=O)]1[CX4;H1;r6]([CH2;!R][CH2;!R]c)[CH2][CH2][CH2][CH2]1',
 'pip4_phenethyl': '[NX3;H1;r6;!$(N-C=O)]1[CH2][CH2][CX4;H1;r6]([CH2;!R][CH2;!R]c)[CH2][CH2]1',
 'pip2_alkyl': '[NX3;H1;r6;!$(N-C=O)]1[CX4;H1;r6]([CH2;!R][CX4;!R])[CH2][CH2][CH2][CH2]1',
 'nmepyr2_any': '[CH3][NX3;r5]1[CX4;H1;r5]([#6;!r5])[CH2][CH2][CH2]1',
 'pip2_any': '[NX3;H1;r6;!$(N-C=O)]1[CX4;H1;r6]([#6;!r6])[CH2][CH2][CH2][CH2]1',
}
pat = Chem.MolFromSmarts(P[cls])
cand = ids.index[(ids.mono_mass >= lo) & (ids.mono_mass <= hi)]
hit = []
for i in cand:
    m = Chem.MolFromSmiles(ids.smiles[i])
    if m is not None and m.HasSubstructMatch(pat):
        hit.append(i)
print(cls, 'hits', len(hit))
mzs = np.load(IX + 'mz.npy', mmap_mode='r'); ws = np.load(IX + 'w.npy', mmap_mode='r')
ident = np.load(IX + 'ident.npy'); prec = np.load(IX + 'prec.npy'); add = np.load(IX + 'adduct.npy'); lib = np.load(IX + 'lib.npy')
rows_by_id = {}
for row in np.flatnonzero(np.isin(ident, np.array(hit))):
    if add[row] == 0:
        rows_by_id.setdefault(int(ident[row]), []).append(row)
for i in sorted(hit, key=lambda i: ids.mono_mass[i])[:maxid]:
    rws = rows_by_id.get(i, [])
    f84 = []
    for r in rws:
        w = np.asarray(ws[r], float) ** 2; mz = np.asarray(mzs[r], float)
        tot = w.sum()
        f84.append(w[np.abs(mz - 84.081) < 0.01].sum() / tot if tot > 0 else 0)
    print(f'== {ids.formula[i]} {ids.mono_mass[i]:.4f} {ids.smiles[i]}  nspec={len(rws)} share84 median={np.median(f84) if f84 else float("nan"):.2f}')
    for r in rws[:nshow]:
        w = np.asarray(ws[r], float); mz = np.asarray(mzs[r], float)
        o = np.argsort(-w); w2 = w**2; w2 = w2 / w2.max() if w2.max() > 0 else w2
        s = '  '.join(f'{mz[j]:.3f}:{w2[j]:.2f}' for j in o[:12] if mz[j] > 0)
        print(f'   {inv_lib.get(int(lib[r]))} prec {prec[r]:.4f}: {s}')
