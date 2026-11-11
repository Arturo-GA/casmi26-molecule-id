"""Look up train spectra (analog index in tools/) for identities matching SMARTS; CHN-only, 1 N, small."""
import sys, re, json
import numpy as np, pandas as pd
from rdkit import Chem
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')
IX = r'C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/tools/analog_index/'
ids = pd.read_parquet(IX + 'identities.parquet')
man = json.load(open(IX + 'manifest.json'))
inv_lib = {v: k for k, v in man['libs'].items()}
ftok = re.compile(r'([A-Z][a-z]?)(\d*)')
def parse(f):
    d = {}
    for el, n in ftok.findall(str(f)):
        d[el] = d.get(el, 0) + (int(n) if n else 1)
    return d
mode = sys.argv[1] if len(sys.argv) > 1 else 'pip'
lo, hi = float(sys.argv[2]) if len(sys.argv) > 2 else 120, float(sys.argv[3]) if len(sys.argv) > 3 else 260
sel = []
for i, r in ids.iterrows():
    if not (lo <= r.mono_mass <= hi):
        continue
    f = parse(r.formula)
    if set(f) - {'C', 'H', 'N'} or f.get('N', 0) != 1:
        continue
    sel.append(i)
print('CHN 1N in mass range:', len(sel))
pats = {
 'pip2': Chem.MolFromSmarts('[NX3;H1;r6]1[CX4;H1;r6]([#6;!r6])[CH2;r6][CH2;r6][CH2;r6][CH2;r6]1'),
 'pip3': Chem.MolFromSmarts('[NX3;H1;r6]1[CH2;r6][CX4;H1;r6]([#6;!r6])[CH2;r6][CH2;r6][CH2;r6]1'),
 'pip4': Chem.MolFromSmarts('[NX3;H1;r6]1[CH2;r6][CH2;r6][CX4;H1;r6]([#6;!r6])[CH2;r6][CH2;r6]1'),
 'nmepyr2': Chem.MolFromSmarts('[CH3][NX3;r5]1[CX4;H1;r5]([#6;!r5])[CH2;r5][CH2;r5][CH2;r5]1'),
 'pyr2': Chem.MolFromSmarts('[NX3;H1;r5]1[CX4;H1;r5]([#6;!r5])[CH2;r5][CH2;r5][CH2;r5]1'),
 'pip1': Chem.MolFromSmarts('[NX3;H0;r6]1([CH2;!r6])[CH2;r6][CH2;r6][CH2;r6][CH2;r6][CH2;r6]1'),
}
want = sys.argv[4].split(',') if len(sys.argv) > 4 else list(pats)
mzs = np.load(IX + 'mz.npy', mmap_mode='r'); ws = np.load(IX + 'w.npy', mmap_mode='r')
ident = np.load(IX + 'ident.npy'); prec = np.load(IX + 'prec.npy'); add = np.load(IX + 'adduct.npy'); lib = np.load(IX + 'lib.npy')
hit = {}
for i in sel:
    m = Chem.MolFromSmiles(ids.smiles[i])
    if m is None: continue
    for k in want:
        if m.HasSubstructMatch(pats[k]):
            hit.setdefault(i, []).append(k)
print('hits', len(hit))
rows_by_id = {}
hs = np.array(sorted(hit))
mask = np.isin(ident, hs)
for row in np.flatnonzero(mask):
    rows_by_id.setdefault(int(ident[row]), []).append(row)
for i in sorted(hit, key=lambda i: ids.mono_mass[i]):
    rws = [r for r in rows_by_id.get(i, []) if add[r] == 0]
    print(f'== {",".join(hit[i])} {ids.formula[i]} {ids.mono_mass[i]:.4f} {ids.smiles[i]}  nspec[M+H]={len(rws)}')
    for r in rws[:int(sys.argv[5]) if len(sys.argv) > 5 else 3]:
        w = np.asarray(ws[r], float); mz = np.asarray(mzs[r], float)
        o = np.argsort(-w); w2 = w**2; w2 = w2 / w2.max() if w2.max() > 0 else w2
        s = '  '.join(f'{mz[j]:.3f}:{w2[j]:.2f}' for j in o if mz[j] > 0)
        print(f'   {inv_lib.get(int(lib[r]))} prec {prec[r]:.4f}: {s}')
