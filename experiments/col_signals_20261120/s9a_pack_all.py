"""S9a: pack EVERY train spectrum as top-K peak arrays (full m/z precision) for the high-resolution model.
Output: results/packall_mz.npy [N,K] float32, results/packall_it.npy [N,K] float16, results/packall_meta.parquet
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / 'results'
K = 128


def main():
    t0 = time.time()
    pf = pq.ParquetFile(ROOT / 'data' / 'train.parquet')
    mcols = ['ingest_lib', 'inchikey14', 'adduct', 'ionization_mode', 'instrument_type', 'precursor_mz',
             'base_peak_intensity', 'collision_energy_orig', 'num_peaks']
    n_total = pf.metadata.num_rows
    mz_out = np.lib.format.open_memmap(OUT / 'packall_mz.npy', mode='w+', dtype=np.float32, shape=(n_total, K))
    it_out = np.lib.format.open_memmap(OUT / 'packall_it.npy', mode='w+', dtype=np.float16, shape=(n_total, K))
    metas, pos = [], 0
    for rg in range(pf.num_row_groups):
        tb = pf.read_row_group(rg, columns=mcols + ['collision_energy_ev', 'ms2_mzs', 'ms2_normalized_intensities'])
        mz_l = tb['ms2_mzs'].combine_chunks()
        it_l = tb['ms2_normalized_intensities'].combine_chunks()
        off = mz_l.offsets.to_numpy().astype(np.int64)
        off = off - off[0]
        mz = mz_l.values.to_numpy(zero_copy_only=False)
        it = it_l.values.to_numpy(zero_copy_only=False)
        n = np.diff(off)
        nrow = len(n)
        seg = np.repeat(np.arange(nrow), n)
        order = np.lexsort((-it, seg))
        seg_s = seg[order]
        rank = np.arange(len(order)) - off[:-1][seg_s]
        keep = rank < K
        a = np.zeros((nrow, K), np.float32)
        b = np.zeros((nrow, K), np.float16)
        a[seg_s[keep], rank[keep]] = mz[order[keep]]
        b[seg_s[keep], rank[keep]] = it[order[keep]]
        mz_out[pos:pos + nrow] = a
        it_out[pos:pos + nrow] = b
        m = tb.select(mcols).to_pandas()
        ce = tb['collision_energy_ev'].to_pylist()
        m['ce_mean'] = [float(np.mean(c)) if c else np.nan for c in ce]
        m['ce_n'] = [len(c) if c else 0 for c in ce]
        metas.append(m)
        pos += nrow
        print(f'rg {rg}: {nrow} rows {time.time() - t0:.0f}s', flush=True)
    mz_out.flush()
    it_out.flush()
    pd.concat(metas, ignore_index=True).to_parquet(OUT / 'packall_meta.parquet')
    print('packed', pos, f'{time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
