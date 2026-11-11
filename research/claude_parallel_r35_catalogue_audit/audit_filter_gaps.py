"""Three residual gaps: undeclared precursor error, polarity incoherence, isotope-labelled catalogue rows.

1) data/train.parquet precursor_error_ppm nulls: how many rows declare no precursor error, and what
   their own recomputed error looks like. R32's quality filter was "if present, |ppm| <= 20", so a
   null row enters the panel unchecked. Traces the R34 panel views back to their train rows through
   R32 row_id and reports, for the views my window audit found beyond 20 ppm, whether the column was
   null. No structure, key or identity is printed.
2) adduct sign vs ionization_mode disagreement in train, by adduct.
3) COCONUT rows that pass the R35 domain filters but carry an explicit isotope label: their RDKit
   mass is shifted while their InChIKey connectivity block is not, so they sit in a window that does
   not belong to them.

usage: python -I audit_filter_gaps.py [project_root]
writes: counts_filter_gaps.json  (single thread, ~1 min)
"""
import os
for _n in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_n] = '1'
import sys, json, re, time, collections
from pathlib import Path
import numpy as np, pandas as pd
import pyarrow as pa, pyarrow.parquet as pq, pyarrow.compute as pc

pa.set_cpu_count(1); pa.set_io_thread_count(1)
HERE = Path(__file__).resolve().parent
ROOT = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE.parents[1]
R32 = ROOT / 'experiments/r32_representation_foundation'
R34 = ROOT / 'experiments/r34_structural_finetuning'
R35 = ROOT / 'experiments/r35_open_retrieval'
TRAIN = ROOT / 'data/train.parquet'
COCO = ROOT / 'data/external/coconut/coconut_structures.parquet'

MONO = {'C': 12.0, 'H': 1.00782503223, 'N': 14.00307400443, 'O': 15.99491461957, 'F': 18.99840316273,
        'P': 30.97376199842, 'S': 31.9720711744, 'Cl': 34.968852682, 'Br': 78.9183376, 'I': 126.9044719,
        'Na': 22.989769282, 'K': 38.9637064864, 'Si': 27.97692653465, 'B': 11.00930536, 'Se': 79.9165213}
ELECTRON = 0.000548579909065
PROTON = MONO['H'] - ELECTRON
WATER = 2 * MONO['H'] + MONO['O']
SHIFTS = {'[M+H]+': PROTON, '[M+NH4]+': MONO['N'] + 4 * MONO['H'] - ELECTRON, '[M-H2O+H]+': PROTON - WATER,
          '[M-2H2O+H]+': PROTON - 2 * WATER, '[M+Na]+': MONO['Na'] - ELECTRON, '[M+K]+': MONO['K'] - ELECTRON,
          '[M-H]-': -PROTON, '[M-H2O-H]-': -PROTON - WATER,
          '[M+CH2O2-H]-': MONO['C'] + 2 * MONO['H'] + 2 * MONO['O'] - PROTON, '[M+Cl]-': MONO['Cl'] + ELECTRON}
FORMULA = re.compile(r'([A-Z][a-z]?)(\d*)')


def formula_mass(f):
    if not isinstance(f, str) or not f:
        return np.nan
    f = f.strip().rstrip('+-'); pos = 0; total = 0.0
    for m in FORMULA.finditer(f):
        if m.start() != pos:
            return np.nan
        pos = m.end(); el = m.group(1)
        if el not in MONO:
            return np.nan
        total += MONO[el] * int(m.group(2) or 1)
    return total if pos == len(f) and total > 0 else np.nan


def main():
    t0 = time.time()
    out = dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
    t = pq.read_table(TRAIN, columns=['adduct', 'ionization_mode', 'precursor_mz', 'precursor_error_ppm',
                                      'molecular_formula', 'ingest_lib', 'instrument_type'], use_threads=False)
    ad = np.asarray(t.column('adduct').to_pylist(), dtype=object)
    mode = np.asarray(t.column('ionization_mode').to_pylist(), dtype=object)
    mz = t.column('precursor_mz').to_numpy(zero_copy_only=False).astype(float)
    errcol = t.column('precursor_error_ppm')
    err = errcol.to_numpy(zero_copy_only=False).astype(float)
    err_null = np.asarray(pc.is_null(errcol.combine_chunks()).to_numpy(zero_copy_only=False), bool) | ~np.isfinite(err)
    lib = np.asarray(t.column('ingest_lib').to_pylist(), dtype=object)
    inst = np.asarray(t.column('instrument_type').to_pylist(), dtype=object)
    forms = np.asarray(t.column('molecular_formula').to_pylist(), dtype=object)
    del t
    uf, inv = np.unique(forms.astype(str), return_inverse=True)
    fm = np.array([formula_mass(f) for f in uf])[inv]
    sh = np.array([SHIFTS.get(a, np.nan) for a in ad])
    own_ppm = (mz - sh - fm) / mz * 1e6
    out['rows'] = int(len(ad))
    out['1_precursor_error_ppm_null_rows'] = int(err_null.sum())
    out['1_null_share'] = float(err_null.mean())
    sel = err_null & np.isfinite(own_ppm)
    out['1_null_rows_own_error'] = dict(n=int(sel.sum()),
                                        **{f'p{p}': float(np.percentile(np.abs(own_ppm[sel]), p)) for p in (50, 90, 99, 100)},
                                        over_20ppm=int((np.abs(own_ppm[sel]) > 20).sum()),
                                        over_1000ppm=int((np.abs(own_ppm[sel]) > 1000).sum()))
    out['1_null_rows_by_library'] = {k: int(v) for k, v in collections.Counter(lib[err_null].tolist()).most_common(12)}
    out['1_null_rows_timsTOF'] = int(np.sum([('tims' in str(s).lower()) for s in inst[err_null]]))
    nonnull = (~err_null) & np.isfinite(own_ppm)
    out['1_declared_rows_own_error_over_20ppm'] = int((np.abs(own_ppm[nonnull]) > 20).sum())
    out['1_declared_rows_with_declared_over_20ppm'] = int((np.abs(err[nonnull]) > 20).sum())
    out['1_note'] = ('R32 census rejected 50130 rows for precursor_error_over20ppm using the declared column; '
                     'rows whose column is null were not checked against any mass')
    # trace the panel views
    pm = pq.read_table(R32 / 'data/packed_metadata.parquet', columns=['row_id', 'precursor_mz', 'adduct'], use_threads=False).to_pandas()
    panels = {}
    for panel in ('development', 'internal'):
        pairs = np.load(R34 / f'inputs/{panel}_pairs.npy', allow_pickle=False)
        rid = pm.row_id.to_numpy()[pairs]
        assert rid.min() >= 0 and rid.max() < len(ad)
        v_null = err_null[rid]
        v_err = err[rid]
        v_own = own_ppm[rid]
        panels[panel] = dict(views=int(rid.size), views_with_null_declared_error=int(v_null.sum()),
                             declared_abs_ppm={f'p{p}': float(np.nanpercentile(np.abs(v_err[~v_null]), p)) for p in (50, 95, 100)},
                             own_abs_ppm_vs_annotated_formula={f'p{p}': float(np.nanpercentile(np.abs(v_own), p)) for p in (50, 95, 100)},
                             views_over_20ppm_own=int(np.nansum(np.abs(v_own) > 20)),
                             views_over_20ppm_own_and_null_declared=int(np.nansum((np.abs(v_own) > 20) & v_null)),
                             libraries_of_views_over_20ppm={k: int(c) for k, c in collections.Counter(
                                 lib[rid[np.abs(v_own) > 20]].tolist()).most_common()},
                             instruments_of_views_over_20ppm={str(k): int(c) for k, c in collections.Counter(
                                 inst[rid[np.abs(v_own) > 20]].tolist()).most_common()},
                             adducts_of_views_over_20ppm={str(k): int(c) for k, c in collections.Counter(
                                 ad[rid[np.abs(v_own) > 20]].tolist()).most_common()})
        panels[panel]['note'] = ('own_abs_ppm here uses the formula annotated in train for that row; the window audit '
                                 'used the identity mass of the R32 roster, so the two agree except where the row and '
                                 'the identity disagree')
    out['1_panel_views'] = panels
    # 2) polarity
    sign = np.array([1 if str(a).endswith('+') else (-1 if str(a).endswith('-') else 0) for a in ad])
    msign = np.array([1 if str(m).lower().startswith('pos') else (-1 if str(m).lower().startswith('neg') else 0) for m in mode])
    bad = (sign != 0) & (msign != 0) & (sign != msign)
    out['2_polarity_mismatch_rows'] = int(bad.sum())
    out['2_polarity_mismatch_by_adduct'] = {str(k): int(v) for k, v in collections.Counter(ad[bad].tolist()).most_common(15)}
    out['2_polarity_mismatch_in_r35_adducts'] = int(np.sum([a in SHIFTS for a in ad[bad]]))
    out['2_polarity_mismatch_by_library'] = {str(k): int(v) for k, v in collections.Counter(lib[bad].tolist()).most_common(8)}
    del ad, mode, mz, err, lib, inst, forms, own_ppm
    # 3) isotope-labelled COCONUT rows that pass the domain filters
    coco = pq.read_table(COCO, columns=['canonical_smiles'], use_threads=False).to_pandas()
    rej = set(pd.read_parquet(HERE / 'coconut_rejected.parquet').row.to_numpy().tolist())
    acc = np.ones(len(coco), bool); acc[list(rej)] = False
    iso = coco.canonical_smiles.fillna('').str.contains(r'\[(\d+)[A-Za-z]', regex=True).to_numpy()
    out['3_coconut_rows_with_isotope_label'] = int(iso.sum())
    out['3_coconut_isotope_rows_accepted'] = int((iso & acc).sum())
    out['3_note'] = ('an accepted isotopologue keeps the connectivity block of its unlabelled twin but its RDKit exact '
                     'mass is shifted by the label, so it can only be admitted into a window that is not its own; '
                     'R35 groups candidates by metric key, so such a row can lend its key a wrong-mass representation')
    out['seconds'] = round(time.time() - t0, 1)
    (HERE / 'counts_filter_gaps.json').write_text(json.dumps(out, indent=1, ensure_ascii=False, default=float), encoding='utf8')
    print(json.dumps(out, indent=1, default=float)[:4000])


if __name__ == '__main__':
    main()
