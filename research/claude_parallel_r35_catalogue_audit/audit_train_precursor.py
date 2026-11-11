"""Precursor / adduct / ppm audit of data/train.parquet metadata (no spectra, no R35 outputs).

Reads only: adduct, adduct_orig, ionization_mode, instrument_type, molecular_formula,
precursor_mz, precursor_error_ppm, ingest_lib. Independent implementation (own monoisotopic
table and generic adduct parser) so that it can be compared with R35 retrieval.SHIFTS.
Also summarises test.parquet acquisition metadata (adducts, polarity, precursor range).

usage: python -I audit_train_precursor.py [project_root]
writes: counts_train_precursor.json next to this script. Single thread, ~2-3 min.
"""
import os
for _n in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_n] = '1'
import sys, json, re, time, collections, hashlib
from pathlib import Path
import numpy as np
import pyarrow as pa, pyarrow.parquet as pq, pyarrow.compute as pc

pa.set_cpu_count(1); pa.set_io_thread_count(1)
HERE = Path(__file__).resolve().parent
ROOT = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE.parents[1]
TRAIN = ROOT / 'data/train.parquet'
TEST = ROOT / 'data/test.parquet'

# Monoisotopic masses (NIST/IUPAC atomic masses of the most abundant isotope), independent of RDKit.
MONO = {'C': 12.0, 'H': 1.00782503223, 'N': 14.00307400443, 'O': 15.99491461957, 'F': 18.99840316273,
        'P': 30.97376199842, 'S': 31.9720711744, 'Cl': 34.968852682, 'Br': 78.9183376, 'I': 126.9044719,
        'Na': 22.989769282, 'K': 38.9637064864, 'Si': 27.97692653465, 'B': 11.00930536, 'Se': 79.9865213,
        'Fe': 55.9349363, 'As': 74.92159457, 'Li': 7.0160034366, 'Mg': 23.985041697, 'Ca': 39.962590863,
        'Zn': 63.92914201, 'Cu': 62.92959772, 'Co': 58.93319429, 'Ni': 57.93534241, 'Mn': 54.93804391,
        'Al': 26.98153853, 'Sn': 119.90220163, 'Hg': 201.9706434, 'Pt': 194.9647917, 'Au': 196.96656879,
        'Ag': 106.9050916, 'Cr': 51.94050623, 'Ti': 47.94794198, 'V': 50.94395704, 'Mo': 97.90540482,
        'W': 183.95093092, 'Ge': 73.921177761, 'Te': 129.906222748, 'Sb': 120.903812, 'Bi': 208.9803991,
        'Pb': 207.9766525, 'Ba': 137.905247, 'Sr': 87.9056125, 'Rb': 84.9117897, 'Cs': 132.905451961,
        'Ga': 68.9255735, 'Pd': 105.9034804, 'Ru': 101.9043441, 'Rh': 102.905498, 'Ir': 192.9629216,
        'Os': 191.961477, 'Re': 186.9557501, 'Zr': 89.9046977, 'Nb': 92.906373, 'Cd': 113.90336509,
        'Tl': 204.9744278, 'D': 2.01410177812}
ELECTRON = 0.000548579909065
C13_SHIFT = 1.00335483507  # 13C - 12C
FORMULA = re.compile(r'([A-Z][a-z]?)(\d*)')


def formula_mass(f):
    if not f:
        return None
    f = str(f).strip().rstrip('+-')
    pos = 0; total = 0.0
    for m in FORMULA.finditer(f):
        if m.start() != pos:
            return None
        pos = m.end(); el = m.group(1); n = int(m.group(2) or 1)
        if el not in MONO:
            return None
        total += MONO[el] * n
    if pos != len(f) or total <= 0:
        return None
    return total


ADDUCT = re.compile(r'^\[(\d*)M((?:[+-][A-Za-z0-9]+)*)\](\d*)([+-])$')
TERM = re.compile(r'([+-])(\d*)([A-Za-z][A-Za-z0-9]*)')
GROUPS = {'NH4': 'NH4', 'H2O': 'H2O', 'CH2O2': 'CH2O2', 'HCOO': 'CHO2', 'HCOOH': 'CH2O2', 'FA': 'CH2O2',
          'CH3OH': 'CH4O', 'MeOH': 'CH4O', 'ACN': 'C2H3N', 'CH3CN': 'C2H3N', 'CH3COOH': 'C2H4O2',
          'HAc': 'C2H4O2', 'Hac': 'C2H4O2', 'CH3COO': 'C2H3O2', 'DMSO': 'C2H6OS', 'NH3': 'NH3',
          'CO2': 'CO2', 'HSO4': 'HSO4', 'HCl': 'HCl', 'IsoProp': 'C3H8O', 'CH3': 'CH3', 'TFA': 'C2HF3O2'}


def adduct_mz(adduct, M):
    """m/z of adduct string for neutral monoisotopic mass M; None if unparsable."""
    m = ADDUCT.match(str(adduct).replace(' ', ''))
    if not m:
        return None
    k = int(m.group(1) or 1); z = int(m.group(3) or 1); sign = 1 if m.group(4) == '+' else -1
    total = k * M
    for sgn, cnt, grp in TERM.findall(m.group(2)):
        gm = formula_mass(GROUPS.get(grp, grp))
        if gm is None:
            return None
        total += (1 if sgn == '+' else -1) * int(cnt or 1) * gm
    total -= sign * z * ELECTRON
    return total / z, k, z, sign


def adduct_shift(adduct):
    r = adduct_mz(adduct, 0.0)
    return None if r is None else r


# Copy of R35 retrieval.SHIFTS values as frozen in inputs/query_manifest.json (for comparison only).
R35_SHIFTS = {'[M+H]+': 1.007276452090935, '[M+NH4]+': 18.033825548090935, '[M-H2O+H]+': -17.003288231909064,
              '[M-2H2O+H]+': -35.01385291590906, '[M+Na]+': 22.989220700090936, '[M+K]+': 38.963158100090936,
              '[M-H]-': -1.007276452090935, '[M-H2O-H]-': -19.017841136090933,
              '[M+CH2O2-H]-': 44.99820285190906, '[M+Cl]-': 34.96940125990906}


def dict_encode(col):
    """Values list + integer index per row; nulls become the explicit label '<null>'."""
    filled = pc.fill_null(col.combine_chunks().cast(pa.string()), '<null>')
    arr = pc.dictionary_encode(filled)
    idx = arr.indices.to_numpy(zero_copy_only=False)
    return arr.dictionary.to_pylist(), np.asarray(idx, dtype=np.int64)


def q(x, ps=(1, 5, 25, 50, 75, 95, 99)):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    if len(x) == 0:
        return None
    return {f'p{p}': float(np.percentile(x, p)) for p in ps} | {'n': int(len(x)), 'mean': float(x.mean())}


def main():
    t0 = time.time()
    out = dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), train=str(TRAIN.relative_to(ROOT)),
               columns_read=['adduct', 'adduct_orig', 'ionization_mode', 'instrument_type', 'molecular_formula',
                             'precursor_mz', 'precursor_error_ppm', 'ingest_lib'], spectra_read=False, labels_joined=False)
    # --- independent adduct constants vs R35 ---
    shifts = {}
    for a, v in R35_SHIFTS.items():
        mine = adduct_shift(a)
        shifts[a] = dict(r35=v, independent=None if mine is None else mine[0],
                         diff_da=None if mine is None else mine[0] - v)
    out['adduct_shift_check'] = shifts
    out['adduct_shift_max_abs_diff_da'] = max(abs(s['diff_da']) for s in shifts.values() if s['diff_da'] is not None)

    t = pq.read_table(TRAIN, columns=out['columns_read'], use_threads=False)
    n = t.num_rows; out['rows'] = n
    formulas, fi = dict_encode(t.column('molecular_formula'))
    adducts, ai = dict_encode(t.column('adduct'))
    adducts_orig, aoi = dict_encode(t.column('adduct_orig'))
    modes, mi = dict_encode(t.column('ionization_mode'))
    insts, ii = dict_encode(t.column('instrument_type'))
    libs, li = dict_encode(t.column('ingest_lib'))
    mz = t.column('precursor_mz').to_numpy(zero_copy_only=False).astype(np.float64)
    err = t.column('precursor_error_ppm').to_numpy(zero_copy_only=False).astype(np.float64)
    del t
    out['dtypes'] = dict(precursor_mz='double (parquet)', precursor_error_ppm='double (parquet)')
    out['adduct_counts'] = {a: int(c) for a, c in zip(*np.unique(ai, return_counts=True)) for a in [adducts[a]]} if False else \
        {adducts[int(k)]: int(v) for k, v in zip(*np.unique(ai, return_counts=True))}
    out['ionization_mode_counts'] = {modes[int(k)]: int(v) for k, v in zip(*np.unique(mi, return_counts=True))}
    out['instrument_counts'] = {insts[int(k)]: int(v) for k, v in zip(*np.unique(ii, return_counts=True))}
    out['ingest_lib_counts'] = {libs[int(k)]: int(v) for k, v in zip(*np.unique(li, return_counts=True))}
    # adduct_orig -> adduct remapping table (top pairs)
    pair = ai.astype(np.int64) * len(adducts_orig) + aoi.astype(np.int64)
    uk, uc = np.unique(pair, return_counts=True)
    remap = collections.defaultdict(dict)
    for k, c in zip(uk, uc):
        remap[adducts[int(k // len(adducts_orig))]][adducts_orig[int(k % len(adducts_orig))]] = int(c)
    out['adduct_orig_by_adduct'] = {a: dict(sorted(v.items(), key=lambda kv: -kv[1])[:12]) for a, v in remap.items()}

    # --- neutral mass per unique formula ---
    fmass = np.array([formula_mass(f) if f is not None else np.nan for f in formulas], float)
    fmass = np.where(np.array([x is None for x in [formula_mass(f) if f is not None else None for f in formulas]]), np.nan, fmass)
    out['formulas_unique'] = len(formulas)
    out['formulas_unparsed'] = [f for f, m in zip(formulas, fmass) if not np.isfinite(m)][:50]
    out['formulas_unparsed_count'] = int((~np.isfinite(fmass)).sum())
    M = fmass[fi]
    # --- theoretical m/z per row via own adduct parser ---
    theo = np.full(n, np.nan)
    adduct_parse = {}
    for j, a in enumerate(adducts):
        r = adduct_mz(a, 1000.0)
        if r is None:
            adduct_parse[a] = None; continue
        # linear in M: mz = (k*M + c)/z  -> recover k/z and c/z from two evaluations
        r0 = adduct_mz(a, 0.0)[0]; r1 = r[0]
        slope = (r1 - r0) / 1000.0; adduct_parse[a] = dict(k_over_z=slope, shift_over_z=r0, k=r[1], z=r[2], sign=r[3])
        sel = ai == j
        theo[sel] = slope * M[sel] + r0
    out['adducts_unparsed'] = [a for a, v in adduct_parse.items() if v is None]
    out['adduct_parse'] = adduct_parse
    ppm = (mz - theo) / theo * 1e6
    valid = np.isfinite(ppm)
    out['rows_with_theoretical_mz'] = int(valid.sum())
    out['ppm_observed_minus_theoretical'] = q(ppm[valid])
    d = ppm - err
    out['train_precursor_error_ppm_vs_own'] = dict(summary=q(d[valid]), abs_over_0p5ppm=int((np.abs(d[valid]) > 0.5).sum()),
                                                   note='train.precursor_error_ppm compared with own (obs-theo)/theo*1e6')
    # polarity consistency
    sign = np.array([adduct_parse[a]['sign'] if adduct_parse[a] else 0 for a in adducts])[ai]
    mode_sign = np.array([1 if str(m).lower().startswith('pos') else (-1 if str(m).lower().startswith('neg') else 0) for m in modes])[mi]
    out['polarity_mismatch_rows'] = int(((sign != 0) & (mode_sign != 0) & (sign != mode_sign)).sum())
    out['polarity_unknown_rows'] = int(((sign == 0) | (mode_sign == 0)).sum())

    def tol_table(mask):
        p = ppm[mask & valid]; a = np.abs(p)
        if len(p) == 0:
            return None
        res = dict(n=int(len(p)), **{f'within_{k}ppm': float((a <= k).mean()) for k in (5, 10, 20, 30, 50)})
        # 13C isotope selection: observed ~ theo + 1.003355/z
        zz = np.array([adduct_parse[x]['z'] if adduct_parse[x] else 1 for x in adducts])[ai][mask & valid]
        iso = (mz[mask & valid] - theo[mask & valid] - C13_SHIFT / zz) / theo[mask & valid] * 1e6
        res['over_20ppm'] = int((a > 20).sum())
        res['over_20ppm_explained_by_13C_within_20ppm'] = int(((a > 20) & (np.abs(iso) <= 20)).sum())
        res['median_ppm'] = float(np.median(p))
        return res

    out['tolerance_all'] = tol_table(np.ones(n, bool))
    out['tolerance_by_adduct'] = {a: tol_table(ai == j) for j, a in enumerate(adducts)}
    out['tolerance_by_instrument'] = {s: tol_table(ii == j) for j, s in enumerate(insts)}
    tims = np.array(['tims' in str(s).lower() for s in insts])[ii]
    out['tolerance_timsTOF_by_adduct'] = {a: tol_table((ai == j) & tims) for j, a in enumerate(adducts)}
    # alternative adduct explanation for rows beyond 20 ppm (same polarity, among R35's 10 adducts)
    alt = collections.Counter(); far = np.flatnonzero(valid & (np.abs(ppm) > 20))
    for a2, s2 in R35_SHIFTS.items():
        sgn2 = 1 if a2.endswith('+') else -1
        cand = far[sign[far] == sgn2]
        p2 = (mz[cand] - (M[cand] + s2)) / (M[cand] + s2) * 1e6
        for i, ok in zip(cand, np.abs(p2) <= 10):
            if ok:
                alt[(adducts[int(ai[i])], a2)] += 1
    out['rows_over_20ppm'] = int(len(far))
    out['rows_over_20ppm_explained_by_other_r35_adduct_within_10ppm'] = {f'{k[0]} -> {k[1]}': v for k, v in alt.most_common(30)}
    # --- R35 window criterion replicated: |(mz - shift) - M| / mz * 1e6 for the 10 adducts ---
    r35 = {}
    for a, s in R35_SHIFTS.items():
        if a not in adducts:
            r35[a] = None; continue
        j = adducts.index(a); sel = (ai == j) & np.isfinite(M)
        e = np.abs((mz[sel] - s) - M[sel]) / mz[sel] * 1e6
        r35[a] = dict(n=int(sel.sum()), **{f'within_{k}ppm': float((e <= k).mean()) for k in (10, 20, 30)})
    out['r35_window_criterion_by_adduct'] = r35
    covered = np.isin(ai, [adducts.index(a) for a in R35_SHIFTS if a in adducts])
    out['rows_with_adduct_in_r35_table'] = int(covered.sum())
    out['rows_with_adduct_outside_r35_table'] = int((~covered).sum())
    out['adducts_outside_r35_table'] = {adducts[int(k)]: int(v) for k, v in zip(*np.unique(ai[~covered], return_counts=True))}
    # --- test metadata ---
    tt = pq.read_table(TEST, columns=['molecule_id', 'adduct', 'ionization_mode', 'instrument_type', 'precursor_mz'], use_threads=False)
    ta = tt.column('adduct').to_pylist(); tm = tt.column('ionization_mode').to_pylist(); ti = tt.column('instrument_type').to_pylist()
    tmz = tt.column('precursor_mz').to_numpy(zero_copy_only=False)
    out['test'] = dict(rows=tt.num_rows, molecules=len(set(tt.column('molecule_id').to_pylist())),
                       adduct_counts=dict(collections.Counter(ta)), ionization_mode_counts=dict(collections.Counter(tm)),
                       instrument_counts=dict(collections.Counter(ti)), precursor_mz=q(tmz),
                       adducts_outside_r35_table=sorted({a for a in ta if a not in R35_SHIFTS}),
                       precursor_dtype=str(tt.schema.field('precursor_mz').type))
    out['train_precursor_mz'] = q(mz)
    out['seconds'] = round(time.time() - t0, 1)
    (HERE / 'counts_train_precursor.json').write_text(json.dumps(out, indent=1, ensure_ascii=False, default=float), encoding='utf8')
    print(json.dumps({k: out[k] for k in ('rows', 'adduct_shift_max_abs_diff_da', 'formulas_unparsed_count', 'adducts_unparsed',
                                          'polarity_mismatch_rows', 'tolerance_all', 'rows_with_adduct_outside_r35_table', 'seconds')},
                     indent=1, default=float))


if __name__ == '__main__':
    main()
