"""S3b: pack the Enveda non-dimer spectra as fixed-size top-K peak arrays for GPU training.

Output: results/pack_mz.npy [N,K] float32, results/pack_it.npy [N,K] float16, results/pack_meta.parquet
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / 'results'
K = 128
A7 = ['[M+H]+', '[M-H]-', '[M+CH2O2-H]-', '[M+Na]+', '[M+NH4]+', '[M+K]+', '[M+Cl]-']


def topk(mz_l, it_l):
    off = mz_l.offsets.to_numpy().astype(np.int64)
    mz = mz_l.values.to_numpy(zero_copy_only=False)
    it = it_l.values.to_numpy(zero_copy_only=False)
    n = np.diff(off)
    nrow = len(n)
    seg = np.repeat(np.arange(nrow), n)
    order = np.lexsort((-it, seg))
    seg_s = seg[order]
    rank = np.arange(len(order)) - (off[:-1] - off[0])[seg_s]
    keep = rank < K
    omz = np.zeros((nrow, K), dtype=np.float32)
    oit = np.zeros((nrow, K), dtype=np.float16)
    omz[seg_s[keep], rank[keep]] = mz[order[keep]]
    oit[seg_s[keep], rank[keep]] = it[order[keep]]
    return omz, oit, it  # noqa: RET504


def main():
    t0 = time.time()
    pf = pq.ParquetFile(ROOT / 'data' / 'train.parquet')
    meta_cols = ['ingest_lib', 'inchikey14', 'adduct', 'precursor_mz', 'base_peak_intensity', 'collision_energy_orig',
                 'num_peaks']
    mzs, its, metas = [], [], []
    for rg in range(pf.num_row_groups):
        tb = pf.read_row_group(rg, columns=meta_cols + ['ms2_mzs', 'ms2_normalized_intensities'])
        lib = tb['ingest_lib']
        mask = pc.and_(pc.or_(pc.equal(lib, 'enveda-180'), pc.equal(lib, 'enveda-np-examples')),
                       pc.is_in(tb['adduct'], value_set=pc.cast(A7, tb['adduct'].type)))
        tb = tb.filter(mask)
        if tb.num_rows == 0:
            continue
        a, b, raw_it = topk(tb['ms2_mzs'].combine_chunks(), tb['ms2_normalized_intensities'].combine_chunks())
        m = tb.select(meta_cols).to_pandas()
        off = tb['ms2_normalized_intensities'].combine_chunks().offsets.to_numpy().astype(np.int64)
        m['sum_int'] = np.add.reduceat(raw_it, (off[:-1] - off[0]))
        mzs.append(a)
        its.append(b)
        metas.append(m)
        print(f'rg {rg}: {len(m)} rows {time.time() - t0:.0f}s', flush=True)
    meta = pd.concat(metas, ignore_index=True)
    np.save(OUT / 'pack_mz.npy', np.concatenate(mzs))
    np.save(OUT / 'pack_it.npy', np.concatenate(its))
    meta.to_parquet(OUT / 'pack_meta.parquet')
    print('packed', len(meta), f'{time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
