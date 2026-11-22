"""Contracts of the EPRIOR module.

1. spectrum_summary reproduces the per-spectrum quantities of COL-SIGNALS S0 on raw train rows, and ce_category
   gives the same class from collision_energy_ev as from collision_energy_orig.
2. mol_features reproduces the stored descriptors and fingerprints of COL-SIGNALS S1a (parsed form).
3. observables built from raw spectra (spectra_table) equal those built from the S0 summaries (the training path).
4. (after e1_train.py prod) the stage runs on the visible test with real 25-candidate lists, keeps every
   candidate set and every leader, and gives the pipeline's leader a better likelihood than chance.

    .cache/casmi-gpu/Scripts/python.exe -I -B experiments/eprior_20261122/check_contracts.py
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / 'results'
SRC = HERE.parent / 'col_signals_20261120' / 'results'
sys.path.insert(0, str(HERE))
import ep_model as EP  # noqa: E402


def main():
    # ---- 1 and 3: raw rows of the first row group that holds enveda-180 spectra
    pf = pq.ParquetFile(ROOT / 'data' / 'train.parquet')
    tb = None
    for rg in range(pf.num_row_groups):
        t = pf.read_row_group(rg).to_pandas()
        t = t[(t.ingest_lib == 'enveda-180') & t.adduct.isin(EP.A7)]
        if len(t) > 3000:
            tb = t.iloc[:6000].reset_index(drop=True)
            break
    s0 = pd.read_parquet(SRC / 'enveda_spectra.parquet')
    s0 = s0[(s0.ingest_lib == 'enveda-180') & s0.adduct.isin(EP.A7)]
    bad = 0
    for r in tb.iloc[:1500].itertuples(index=False):
        s, prec, ent, wmz, n1 = EP.spectrum_summary(r.ms2_mzs, r.ms2_normalized_intensities, r.precursor_mz)
        m = s0[(s0.inchikey14 == r.inchikey14) & (s0.adduct == r.adduct) & (s0.collision_energy_orig == r.collision_energy_orig)
               & np.isclose(s0.base_peak_intensity, r.base_peak_intensity) & (s0.n_peaks == len(r.ms2_mzs))]
        ok = len(m) >= 1 and (np.isclose(m.sum_int, s).any() and np.isclose(m.prec_int, prec, atol=1e-9).any()
                              and np.isclose(m.entropy, ent).any() and np.isclose(m.wmz, wmz).any() and np.isclose(m.n_ge1pct, n1).any())
        bad += not ok
        a = EP.ce_category(r.collision_energy_ev, None)
        b = EP.ce_category(None, r.collision_energy_orig)
        assert a == b, (r.collision_energy_ev, r.collision_energy_orig, a, b)
    assert bad == 0, bad
    print('1. PASS spectrum_summary == S0 summaries and ce_category(ev) == ce_category(orig) on 1500 train spectra')
    # ---- 3
    keys = tb.inchikey14.unique()[:400]
    raw = pf.read_row_group(rg).to_pandas()
    raw = raw[(raw.ingest_lib == 'enveda-180') & raw.inchikey14.isin(keys)]
    o1 = EP.observables(EP.spectra_table(raw, 'inchikey14'), 'inchikey14')
    sub = s0[s0.inchikey14.isin(keys)]
    full = pq.read_table(ROOT / 'data' / 'train.parquet', columns=['ingest_lib', 'inchikey14'], filters=[('ingest_lib', '=', 'enveda-180')]).to_pandas()
    in_rg = raw.groupby('inchikey14').size()
    tot = full[full.inchikey14.isin(keys)].groupby('inchikey14').size()
    whole = [k for k in keys if in_rg.get(k, 0) == tot.get(k, -1)]          # molecules entirely inside this row group
    sys.path.insert(0, str(HERE))
    from e1_train import spectra_tab
    o2 = EP.observables(spectra_tab(sub.assign(collision_energy_orig=sub.collision_energy_orig.str.replace(';', ',', regex=False))), 'inchikey14')
    a, b = o1.loc[whole].values, o2.loc[whole].values
    assert np.allclose(np.nan_to_num(a, nan=-99), np.nan_to_num(b, nan=-99), atol=1e-4), float(np.nanmax(np.abs(a - b)))
    print(f'3. PASS observables from raw spectra == observables from S0 summaries on {len(whole)} molecules')
    # ---- 2
    sm = pd.read_parquet(SRC / 'struct_meta.parquet', columns=['normalized_smiles'])
    fp0 = np.load(SRC / 'struct_fp.npy', mmap_mode='r')
    ds0 = np.load(SRC / 'struct_desc.npy', mmap_mode='r')
    idx = np.random.default_rng(0).choice(len(sm), 400, replace=False)
    for i in idx:
        f, d = EP.smiles_features(sm.normalized_smiles.values[i], normal=False)
        assert (np.unpackbits(f) == np.asarray(fp0[i])).all()
        assert np.allclose(np.nan_to_num(d, nan=0.0), np.nan_to_num(np.asarray(ds0[i]), nan=0.0), rtol=1e-4, atol=1e-4), i
    print('2. PASS mol_features == stored descriptors and fingerprints on 400 train structures')
    # ---- 4
    if not (OUT / 'eprior.pt').is_file():
        print('4. SKIP: results/eprior.pt not trained yet')
        return
    sub_csv = ROOT / 'submissions/public_best_20261116/run_v1/final_audits/submission.csv'
    tmp = Path(tempfile.mkdtemp(prefix='eprior_visible_'))
    out = tmp / 'out.csv'
    log = subprocess.run([sys.executable, '-I', '-B', str(HERE / 'ep_stage.py'), str(OUT), str(sub_csv), str(ROOT / 'data/test.parquet'),
                          str(out), 'cpu', '600', '5', '0', '0', json.dumps(dict(PATTERN=0.0, ENERGY=1.0, SHAPE=1.0, ABS=1.0, RATIO=1.0))],
                         capture_output=True, text=True)
    print(log.stdout.strip())
    assert log.returncode == 0, log.stderr[-2000:]
    old = pd.read_csv(sub_csv, dtype=str, keep_default_na=False)
    new = pd.read_csv(out, dtype=str, keep_default_na=False)
    rep = json.loads(Path(str(out) + '.report.json').read_text())
    # gamma 0, free leader: the output order is the likelihood order -> where does the pipeline's leader land?
    pos = np.array([b.split(';').index(a.split(';')[0]) + 1 for a, b in zip(old.smiles, new.smiles)])
    print(f"4. stage on the visible test: active {rep['active']}/400, observed {rep['observed_fraction']}; "
          f"by likelihood alone the pipeline's leader is ranked {np.median(pos):.0f} (median) of 25, first in {(pos == 1).mean():.1%}, "
          f'top 5 in {(pos <= 5).mean():.1%} (chance: 13, 4 %, 20 %); {rep["seconds"]:.0f}s')
    assert (pos <= 5).mean() > 0.35
    log = subprocess.run([sys.executable, '-I', '-B', str(HERE / 'ep_stage.py'), str(OUT), str(sub_csv), str(ROOT / 'data/test.parquet'),
                          str(out), 'cpu', '600', '5', '1'], capture_output=True, text=True)
    assert log.returncode == 0, log.stderr[-2000:]
    new = pd.read_csv(out, dtype=str, keep_default_na=False)
    rep = json.loads(Path(str(out) + '.report.json').read_text())
    assert all(a.split(';')[0] == b.split(';')[0] and sorted(a.split(';')) == sorted(b.split(';')) for a, b in zip(old.smiles, new.smiles))
    print(f"   default settings (leader kept): lists changed {rep['lists_changed']}, rank 2 changed {rep['rank2_changed']}, "
          f"positions changed per list {rep['mean_positions_changed']:.1f}; leaders and candidate sets identical: PASS")
    (OUT / 'visible_stage.json').write_text(json.dumps(rep, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
