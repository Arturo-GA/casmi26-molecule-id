"""S0: per-spectrum summaries of the Enveda rows of train.parquet (and of test.parquet).

Only reductions of the peak arrays; no structures are used here. Output: results/enveda_spectra.parquet
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / 'results'
OUT.mkdir(exist_ok=True)
C13 = 1.0033548


def summarize(tb: pa.Table) -> pd.DataFrame:
    mz_l = tb['ms2_mzs'].combine_chunks()
    it_l = tb['ms2_normalized_intensities'].combine_chunks()
    off = mz_l.offsets.to_numpy().astype(np.int64)
    mz = mz_l.values.to_numpy(zero_copy_only=False)
    it = it_l.values.to_numpy(zero_copy_only=False)
    n = np.diff(off)
    assert (n > 0).all(), 'empty spectrum'
    start = off[:-1]
    pmz = tb['precursor_mz'].to_numpy(zero_copy_only=False)
    pm = np.repeat(pmz, n)
    red = lambda x: np.add.reduceat(x, start)  # noqa: E731
    s = red(it)
    mx = np.maximum.reduceat(it, start)
    mn = np.minimum.reduceat(it, start)
    d = mz - pm
    tol = np.maximum(0.01, pm * 10e-6)
    prec = red(it * (np.abs(d) <= tol))
    m1 = red(it * (np.abs(d - C13) <= 0.012))
    m2 = red(it * ((d >= 1.985) & (d <= 2.015)))
    above = red(it * (d > 3.0))
    below = red(it * (d < -1.5))
    p = it / np.repeat(s, n)
    ent = -red(p * np.log(np.clip(p, 1e-300, None)))
    wmz = red(it * mz) / s
    low = red(it * (mz < 100.0))
    n1 = red((it >= 0.01 * np.repeat(mx, n)).astype(np.float64))
    n10 = red((it >= 0.10 * np.repeat(mx, n)).astype(np.float64))
    # neutral losses from the precursor (on precursor-normalised scale): water, ammonia, CO, CO2, 162 hexose
    def loss(delta, t=0.006):
        return red(it * (np.abs(d + delta) <= t))
    out = pd.DataFrame({
        'n_peaks': n, 'sum_int': s, 'max_int': mx, 'min_int': mn, 'prec_int': prec, 'm1_int': m1,
        'm2_int': m2, 'above_int': above, 'below_int': below, 'entropy': ent, 'wmz': wmz,
        'low_int': low, 'n_ge1pct': n1, 'n_ge10pct': n10,
        'l_h2o': loss(18.010565), 'l_nh3': loss(17.026549), 'l_co': loss(27.994915),
        'l_co2': loss(43.989829), 'l_hex': loss(162.052824), 'l_ch3': loss(15.023475),
        'l_hcooh': loss(46.005479),
    })
    return out


def main():
    t0 = time.time()
    pf = pq.ParquetFile(ROOT / 'data' / 'train.parquet')
    meta_cols = ['ingest_lib', 'inchikey14', 'molecular_formula', 'adduct', 'ionization_mode', 'precursor_mz',
                 'precursor_error_ppm', 'base_peak_intensity', 'collision_energy_orig']
    parts = []
    for rg in range(pf.num_row_groups):
        tb = pf.read_row_group(rg, columns=meta_cols + ['ms2_mzs', 'ms2_normalized_intensities'])
        lib = tb['ingest_lib']
        mask = pc.or_(pc.equal(lib, 'enveda-180'), pc.equal(lib, 'enveda-np-examples'))
        tb = tb.filter(mask)
        if tb.num_rows == 0:
            continue
        df = tb.select(meta_cols).to_pandas()
        df = pd.concat([df.reset_index(drop=True), summarize(tb)], axis=1)
        parts.append(df)
        print(f'rg {rg}: {len(df)} rows, {time.time() - t0:.0f}s', flush=True)
    full = pd.concat(parts, ignore_index=True)
    full.to_parquet(OUT / 'enveda_spectra.parquet')
    print('train enveda rows', len(full))

    tb = pq.read_table(ROOT / 'data' / 'test.parquet')
    tcols = ['molecule_id', 'spectrum_id', 'adduct', 'ionization_mode', 'precursor_mz', 'base_peak_intensity',
             'collision_energy_orig']
    tb = tb.cast(pa.schema([f.with_type(pa.list_(pa.float64())) if f.name.startswith('ms2_') else
                            (f.with_type(pa.string()) if pa.types.is_large_string(f.type) else f)
                            for f in tb.schema if f.name in tcols + ['ms2_mzs', 'ms2_normalized_intensities']])
                 ) if False else tb
    mzs = pa.array(tb['ms2_mzs'].to_pylist(), type=pa.list_(pa.float64()))
    its = pa.array(tb['ms2_normalized_intensities'].to_pylist(), type=pa.list_(pa.float64()))
    t2 = pa.table({'ms2_mzs': mzs, 'ms2_normalized_intensities': its, 'precursor_mz': tb['precursor_mz']})
    tdf = pd.concat([tb.select(tcols).to_pandas().reset_index(drop=True), summarize(t2)], axis=1)
    tdf.to_parquet(OUT / 'test_spectra.parquet')
    print('test rows', len(tdf), f'total {time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
