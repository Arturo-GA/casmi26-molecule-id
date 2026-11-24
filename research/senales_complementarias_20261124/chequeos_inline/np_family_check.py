"""Quick check (read-only): do the organizer's 250 natural-product examples come in families of related molecules?

If many molecules have a close structural analog inside the same set, and the analog can be found from the spectra alone
(modified cosine between the two molecules' spectra), a transductive signal is possible on the hidden test: propagate a
confident identification to its spectral neighbours (apply the mass shift as a structural edit). Prints:
  - per molecule, the best Tanimoto (Morgan r2, 2048) to another molecule of the set;
  - the formula difference to that nearest analog (common NP edits: CH2, O, hexose, deoxyhexose, pentose, acyl groups);
  - per molecule, the best spectral neighbour (modified cosine of merged spectra, same polarity) and how often it is a
    structural analog.
"""
import sys
from collections import Counter

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, rdMolDescriptors

RDLogger.DisableLog('rdApp.*')
SRC = sys.argv[1]
LIB = sys.argv[2] if len(sys.argv) > 2 else 'enveda-np-examples'
cols = ['ingest_lib', 'normalized_smiles', 'inchikey14', 'molecular_formula', 'ionization_mode', 'instrument_type', 'adduct',
        'precursor_mz', 'ms2_mzs', 'ms2_normalized_intensities', 'collision_energy_ev']
t = pq.read_table(SRC, columns=cols, filters=[('ingest_lib', '=', LIB)]).to_pandas()
print(LIB, 'spectra', len(t), 'molecules', t.inchikey14.nunique())
print('instrument', dict(Counter(t.instrument_type)), '| polarity', dict(Counter(t.ionization_mode)))
print('adducts', dict(Counter(t.adduct).most_common(8)))

mols = t.drop_duplicates('inchikey14')[['inchikey14', 'normalized_smiles', 'molecular_formula']].reset_index(drop=True)
fps, heavy = [], []
for s in mols.normalized_smiles:
    m = Chem.MolFromSmiles(s)
    fps.append(AllChem.GetMorganFingerprintAsBitVect(m, 2, 2048))
    heavy.append(m.GetNumHeavyAtoms())
n = len(mols)
T = np.zeros((n, n))
for i in range(n):
    T[i] = DataStructs.BulkTanimotoSimilarity(fps[i], fps)
np.fill_diagonal(T, -1)
best = T.max(1)
arg = T.argmax(1)
print('\nheavy atoms median', int(np.median(heavy)))
for thr in (0.5, 0.6, 0.7, 0.8, 0.9):
    print(f'molecules with an analog at Tanimoto >= {thr}: {int((best >= thr).sum())} of {n}')


def formula_counts(f):
    m = Chem.MolFromSmiles('C')  # placeholder to keep rdkit imported
    out, num, el = Counter(), '', ''
    import re
    for e, k in re.findall(r'([A-Z][a-z]?)(\d*)', f):
        out[e] += int(k) if k else 1
    return out


EDITS = {'CH2': {'C': 1, 'H': 2}, 'O': {'O': 1}, 'H2': {'H': 2}, 'hexose C6H10O5': {'C': 6, 'H': 10, 'O': 5},
         'deoxyhexose C6H10O4': {'C': 6, 'H': 10, 'O': 4}, 'pentose C5H8O4': {'C': 5, 'H': 8, 'O': 4},
         'glucuronide C6H8O6': {'C': 6, 'H': 8, 'O': 6}, 'acetyl C2H2O': {'C': 2, 'H': 2, 'O': 1},
         'malonyl C3H2O3': {'C': 3, 'H': 2, 'O': 3}, 'coumaroyl C9H6O2': {'C': 9, 'H': 6, 'O': 2},
         'caffeoyl C9H6O3': {'C': 9, 'H': 6, 'O': 3}, 'feruloyl C10H8O3': {'C': 10, 'H': 8, 'O': 3},
         'galloyl C7H4O4': {'C': 7, 'H': 4, 'O': 4}, 'prenyl C5H8': {'C': 5, 'H': 8}, 'CH2O (methoxy vs H)': {'C': 1, 'H': 2, 'O': 1},
         'H2O': {'H': 2, 'O': 1}, 'CO2': {'C': 1, 'O': 2}, 'SO3': {'S': 1, 'O': 3}}
diffs = Counter()
for i in range(n):
    if best[i] < 0.6:
        continue
    a, b = formula_counts(mols.molecular_formula[i]), formula_counts(mols.molecular_formula[arg[i]])
    d = {e: a[e] - b[e] for e in set(a) | set(b) if a[e] != b[e]}
    if not d:
        diffs['same formula (isomer)'] += 1
        continue
    name = None
    for k, v in EDITS.items():
        if d == v or d == {e: -c for e, c in v.items()}:
            name = k
            break
    diffs[name or 'other'] += 1
print('\nformula difference to the nearest analog (analog Tanimoto >= 0.6):', dict(diffs.most_common()))


def merged(g):
    """One spectrum per molecule and polarity: union of all its spectra, 0.01 Da bins, max sqrt-intensity."""
    out = {}
    for pol, gg in g.groupby('ionization_mode'):
        mz = np.concatenate([np.asarray(x, float) for x in gg.ms2_mzs])
        it = np.concatenate([np.asarray(x, float) for x in gg.ms2_normalized_intensities])
        if len(mz) == 0:
            continue
        b = np.round(mz, 2)
        df = pd.DataFrame({'b': b, 'mz': mz, 'i': np.sqrt(np.clip(it, 0, None))}).sort_values('i', ascending=False).drop_duplicates('b')
        df = df.head(150)
        prec = float(gg.precursor_mz.median())
        neutral_shift = prec  # precursor m/z of this polarity; differences between molecules use the same adduct family
        out[pol] = (df.mz.values, df.i.values / np.linalg.norm(df.i.values), prec)
    return out


def mod_cos(A, B, tol=0.01):
    mza, ia, pa = A
    mzb, ib, pb = B
    shift = pa - pb
    cand = []
    for s in (0.0, shift) if abs(shift) > tol else (0.0,):
        d = np.abs(mza[:, None] - (mzb[None, :] + s))
        ii, jj = np.nonzero(d <= tol)
        cand += [(ia[x] * ib[y], x, y) for x, y in zip(ii, jj)]
    cand.sort(reverse=True)
    ua, ub, tot = set(), set(), 0.0
    for v, x, y in cand:
        if x in ua or y in ub:
            continue
        ua.add(x); ub.add(y); tot += v
    return tot


spec = {k: merged(g) for k, g in t.groupby('inchikey14')}
keys = list(mols.inchikey14)
S = np.zeros((n, n))
for i in range(n):
    for j in range(i + 1, n):
        a, b = spec.get(keys[i], {}), spec.get(keys[j], {})
        v = max([mod_cos(a[p], b[p]) for p in a if p in b] or [0.0])
        S[i, j] = S[j, i] = v
np.fill_diagonal(S, -1)
sb, sarg = S.max(1), S.argmax(1)
print('\nbest spectral neighbour (modified cosine, merged spectra, same polarity):')
for thr in (0.5, 0.6, 0.7, 0.8):
    sel = sb >= thr
    if sel.sum():
        print(f'  cosine >= {thr}: {int(sel.sum())} molecules; their spectral neighbour is a structural analog (Tanimoto >= 0.6) in '
              f'{int((T[np.arange(n), sarg][sel] >= 0.6).sum())}, >= 0.4 in {int((T[np.arange(n), sarg][sel] >= 0.4).sum())}')
print('  molecules with a structural analog (>= 0.6) whose spectral neighbour IS that analog family (top-3 by cosine contains a >= 0.6 analog):',
      int(sum((best[i] >= 0.6) and (T[i, np.argsort(-S[i])[:3]] >= 0.6).any() for i in range(n))), 'of', int((best >= 0.6).sum()))
