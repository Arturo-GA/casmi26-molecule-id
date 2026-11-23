"""ICE-FT phase 2: slim table of PUBLIC-LIBRARY spectra of the training file (natural-product-rich chemistry measured
on other instruments), to fine-tune together with the timsTOF spectra so the model does not forget natural products.

    .venv\\Scripts\\python.exe -X utf8 experiments\\ice_ft_own_20261123\\prep_local_lib.py [N_ORBITRAP]
Keeps supported adducts and rows with exactly one collision energy in eV; every QTOF spectrum and a sample of the
Orbitrap ones; instrument family as ms-pred names it. Output: payload/slim_lib.parquet (same columns as slim_full
plus `instrument`).
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PAY = HERE / 'payload'
AMAP = {'[M+CH2O2-H]-': '[M+CHO2]-', '[M-2H2O+H]+': '[M+H-2H2O]+'}
IONS = {'[M+H]+', '[M+Na]+', '[M+K]+', '[M-H2O+H]+', '[M+NH4]+', '[M]+', '[M+H-2H2O]+', '[M+H-NH3]+', '[M+H-CH2O2]+', '[M+CHO2]-', '[M-H]-',
        '[M+Cl]-', '[M-H2O-H]-', '[M-H-CO2]-'}
KEEP = 128


def fam(s):
    s = str(s or '').lower()
    if any(t in s for t in ('orbitrap', 'qft', 'exactive', 'hcd', 'lumos', 'fusion', 'exploris')):
        return 'Orbitrap'
    if 'itft' in s or 'it-ft' in s or 'ltq' in s:
        return 'IT-FT'
    if 'tof' in s:
        return 'QTOF'
    return 'Unknown'


def h(s):
    return int(hashlib.blake2b(s.encode(), digest_size=8).hexdigest(), 16)


def main():
    n_orbi = int(sys.argv[1]) if len(sys.argv) > 1 else 100_000
    cols = ['ingest_lib', 'inchikey14', 'normalized_smiles', 'adduct', 'instrument_type', 'precursor_mz', 'collision_energy_ev', 'ms2_mzs', 'ms2_normalized_intensities']
    out = dict(lib=[], row=[], smiles=[], ik14=[], ion=[], precursor=[], ce=[], instrument=[], mz=[], it=[])
    stats = dict(seen=0, kept=0)
    orbi_total = 492_521                      # single-energy supported Orbitrap rows counted in the census
    thr = int(1000 * n_orbi / orbi_total)
    base = 0
    for b in pq.ParquetFile(ROOT / 'data' / 'train.parquet').iter_batches(batch_size=100_000, columns=cols):
        d = b.to_pandas()
        d['row'] = np.arange(base, base + len(d))
        base += len(d)
        d = d[~d.ingest_lib.isin(['enveda-180', 'enveda-np-examples'])]
        if not len(d):
            continue
        stats['seen'] += len(d)
        d = d.assign(ion=d.adduct.replace(AMAP))
        d = d[d.ion.isin(IONS)]
        for r in d.itertuples(index=False):
            ce = r.collision_energy_ev
            if ce is None or len(ce) != 1 or not np.isfinite(float(ce[0])) or float(ce[0]) <= 0:
                continue
            f = fam(r.instrument_type)
            if f == 'Orbitrap' and h(r.normalized_smiles) % 1000 >= thr:
                continue
            if f in ('IT-FT', 'Unknown'):
                continue
            mz = np.asarray(r.ms2_mzs, float)
            it = np.asarray(r.ms2_normalized_intensities, float)
            k = (mz <= r.precursor_mz + 1) & (it > 0) & np.isfinite(mz) & np.isfinite(it)
            mz, it = mz[k], it[k]
            if len(mz) < 3:
                continue
            it = it / it.max()
            o = np.argsort(-it)[:KEEP]
            out['lib'].append(r.ingest_lib); out['row'].append(int(r.row)); out['smiles'].append(r.normalized_smiles); out['ik14'].append(r.inchikey14)
            out['ion'].append(r.ion); out['precursor'].append(float(r.precursor_mz)); out['ce'].append('%.0f' % abs(float(ce[0]))); out['instrument'].append(f)
            out['mz'].append(mz[o].astype(np.float32)); out['it'].append(it[o].astype(np.float32))
            stats['kept'] += 1
    t = pa.table({k: (pa.array(v, type=pa.list_(pa.float32())) if k in ('mz', 'it') else v) for k, v in out.items()})
    p = PAY / 'slim_lib.parquet'
    pq.write_table(t, p, compression='zstd')
    df = t.select(['lib', 'ik14', 'instrument', 'ce']).to_pandas()
    stats.update(molecules=int(df.ik14.nunique()), by_instrument=df.instrument.value_counts().to_dict(), by_lib=df.lib.value_counts().to_dict(), bytes=p.stat().st_size)
    (PAY / 'slim_lib.json').write_text(json.dumps(stats, indent=1), encoding='utf-8')
    print(json.dumps(stats, indent=1))


if __name__ == '__main__':
    main()
