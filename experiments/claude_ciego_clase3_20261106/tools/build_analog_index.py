"""Compact train index for spectral analog search (no labels of any evaluation panel are read).

One row per train spectrum: precursor m/z, polarity, adduct code, library code, identity index and the
16 most intense fragment peaks below the precursor (m/z float32, sqrt-intensity unit-normalised float16).
Identities table: inchikey14, one SMILES, molecular formula, monoisotopic mass from the formula.
Output: tools/analog_index/*.npy + identities.parquet + manifest.json (~300 MB). CPU one thread.
"""
import os
for n in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ[n] = '1'
import json, re, time, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

pa.set_cpu_count(1); pa.set_io_thread_count(1)
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SRC = ROOT / 'data' / 'train.parquet'
OUT = HERE / 'analog_index'
OUT.mkdir(exist_ok=True)
K = 16
MASS = {'C': 12.0, 'H': 1.00782503223, 'N': 14.00307400443, 'O': 15.99491461957, 'P': 30.97376199842,
        'S': 31.9720711744, 'F': 18.99840316273, 'Cl': 34.968852682, 'Br': 78.9183376, 'I': 126.9044719,
        'Si': 27.97692653465, 'B': 11.00930536, 'Se': 79.9165218, 'Na': 22.989769282, 'K': 38.9637064864,
        'As': 74.92159457, 'Fe': 55.93493633, 'Mg': 23.985041697, 'Ca': 39.962590863, 'Zn': 63.92914201,
        'Cu': 62.92959772, 'Co': 58.93319429, 'Hg': 201.97064340, 'Sn': 119.90220163, 'Al': 26.98153841,
        'Ge': 73.921177761, 'Te': 129.906222748, 'Pt': 194.9647917, 'Gd': 157.9241123, 'Li': 7.016003437,
        'Mn': 54.93804391, 'Ni': 57.93534241, 'Cr': 51.94050623, 'Ag': 106.9050916, 'Au': 196.96656879,
        'Bi': 208.9803991, 'Sb': 120.903812, 'Ti': 47.94794198, 'V': 50.94395704, 'Mo': 97.90540482,
        'W': 183.95093092, 'Ba': 137.905247, 'Sr': 87.9056125, 'Tl': 204.9744278, 'Pb': 207.9766525,
        'Ru': 101.9043441, 'Rh': 102.905498, 'Pd': 105.9034804, 'Cd': 113.90336509, 'In': 114.903878776,
        'Zr': 89.9046977, 'Nd': 141.907729, 'La': 138.9063563, 'Ce': 139.9054431, 'Eu': 152.921238,
        'Re': 186.9557501, 'Os': 191.961477, 'Ir': 192.9629216, 'Cs': 132.905451961, 'Rb': 84.9117897379,
        'Ga': 68.9255735, 'Y': 88.9058403, 'Sc': 44.95590828, 'Be': 9.0121831, 'U': 238.0507884, 'D': 2.01410177812}
FTOK = re.compile(r'([A-Z][a-z]?)(\d*)')


def formula_mass(f):
    if not isinstance(f, str) or not f:
        return np.nan
    tot = 0.0
    for el, n in FTOK.findall(f.replace('+', '').replace('-', '')):
        if el not in MASS:
            return np.nan
        tot += MASS[el] * (int(n) if n else 1)
    return tot


t0 = time.time()
pf = pq.ParquetFile(SRC)
n_total = pf.metadata.num_rows
cols = ['ms2_mzs', 'ms2_normalized_intensities', 'precursor_mz', 'ionization_mode', 'adduct', 'ingest_lib',
        'inchikey14', 'normalized_smiles', 'molecular_formula']
prec_all = np.zeros(n_total, np.float32)
mode_all = np.zeros(n_total, np.int8)
add_all = np.zeros(n_total, np.int8)
lib_all = np.zeros(n_total, np.int8)
ident_all = np.zeros(n_total, np.int32)
mz_all = np.zeros((n_total, K), np.float32)
w_all = np.zeros((n_total, K), np.float16)
adducts, libs, ident_ix = {}, {}, {}
ident_rows = []
pos = 0
for batch in pf.iter_batches(batch_size=50000, columns=cols):
    mz_list = batch.column('ms2_mzs')
    it_list = batch.column('ms2_normalized_intensities')
    offs = mz_list.offsets.to_numpy()
    mzf = mz_list.values.to_numpy(zero_copy_only=False)
    itf = it_list.values.to_numpy(zero_copy_only=False)
    prec = batch.column('precursor_mz').to_numpy(zero_copy_only=False)
    m = len(prec)
    row = np.repeat(np.arange(m), np.diff(offs))
    keep = (mzf < prec[row] - 0.5) & (itf >= 0.01) & np.isfinite(mzf) & np.isfinite(itf)
    row_k, mz_k, it_k = row[keep], mzf[keep], itf[keep]
    order = np.lexsort((-it_k, row_k))
    row_k, mz_k, it_k = row_k[order], mz_k[order], it_k[order]
    first = np.r_[0, np.flatnonzero(np.diff(row_k)) + 1]
    counts = np.diff(np.r_[first, len(row_k)])
    rank = np.arange(len(row_k)) - np.repeat(first, counts)
    sel = rank < K
    r_s, k_s, mz_s, it_s = row_k[sel], rank[sel], mz_k[sel], it_k[sel]
    w = np.sqrt(it_s)
    norm = np.zeros(m); np.add.at(norm, r_s, w * w); norm = np.sqrt(np.maximum(norm, 1e-12))
    mz_all[pos + r_s, k_s] = mz_s
    w_all[pos + r_s, k_s] = (w / norm[r_s]).astype(np.float16)
    prec_all[pos:pos + m] = prec
    mode_all[pos:pos + m] = np.where(np.array(batch.column('ionization_mode').to_pylist()) == 'negative', -1, 1)
    for col, store, dst in (('adduct', adducts, add_all), ('ingest_lib', libs, lib_all)):
        vals = batch.column(col).to_pylist()
        dst[pos:pos + m] = [store.setdefault(v, len(store)) for v in vals]
    ik = batch.column('inchikey14').to_pylist()
    smi = batch.column('normalized_smiles').to_pylist()
    fo = batch.column('molecular_formula').to_pylist()
    ids = np.empty(m, np.int32)
    for j in range(m):
        k = ik[j]
        if k not in ident_ix:
            ident_ix[k] = len(ident_rows)
            ident_rows.append((k, smi[j], fo[j]))
        ids[j] = ident_ix[k]
    ident_all[pos:pos + m] = ids
    pos += m
    print(f'{pos}/{n_total} {time.time() - t0:.0f}s', flush=True)

assert pos == n_total
idf = pd.DataFrame(ident_rows, columns=['inchikey14', 'smiles', 'formula'])
idf['mono_mass'] = [formula_mass(f) for f in idf.formula]
for name, arr in (('prec', prec_all), ('mode', mode_all), ('adduct', add_all), ('lib', lib_all),
                  ('ident', ident_all), ('mz', mz_all), ('w', w_all)):
    np.save(OUT / f'{name}.npy', arr)
idf.to_parquet(OUT / 'identities.parquet', index=False)
man = dict(source=str(SRC.relative_to(ROOT)), rows=int(n_total), identities=len(idf), peaks_per_spectrum=K,
           peak_rule='fragments below precursor-0.5 Da, intensity>=0.01, top16 by intensity, sqrt weights unit norm',
           adducts=adducts, libs=libs, seconds=round(time.time() - t0, 1),
           files={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(OUT.glob('*')) if p.suffix in ('.npy', '.parquet')})
(OUT / 'manifest.json').write_text(json.dumps(man, indent=2), encoding='utf-8')
print('done', man['seconds'], 's', len(idf), 'identities', flush=True)
