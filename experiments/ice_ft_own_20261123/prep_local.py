"""ICE-FT: slim training table for the pod (no credentials, only competition training spectra of the timsTOF sets).

    .venv\\Scripts\\python.exe -X utf8 experiments\\ice_ft_own_20261123\\prep_local.py [smoke|full]
Keeps the rows the ms-pred constants can represent (supported adduct, one collision energy), the 128 most intense
peaks (max-normalised, NOT square-rooted: the pod chooses the transform) and writes
  payload/slim_<mode>.parquet    lib, row, smiles, ion, precursor, ce, mz, it
  payload/holdout_ik14.txt       molecules that must never be trained on (natural-product examples + half B of my benches)
"""
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PAY = HERE / 'payload'
SRC = ROOT / 'experiments' / 'col_signals_20261120' / 'results'
AMAP = {'[M+CH2O2-H]-': '[M+CHO2]-', '[M-2H2O+H]+': '[M+H-2H2O]+'}       # parquet spelling -> ms-pred spelling
IONS = {'[M+H]+', '[M+Na]+', '[M+K]+', '[M-H2O+H]+', '[M+NH4]+', '[M]+', '[M+H-2H2O]+', '[M+H-NH3]+', '[M+H-CH2O2]+', '[M+CHO2]-', '[M-H]-',
        '[M+Cl]-', '[M-H2O-H]-', '[M-H-CO2]-'}
LIBS = ('enveda-180', 'enveda-np-examples')
KEEP = 128


def h(s):
    return int(hashlib.blake2b(s.encode(), digest_size=8).hexdigest(), 16)


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else 'smoke'
    PAY.mkdir(exist_ok=True)
    sm = pd.read_parquet(SRC / 'struct_meta.parquet', columns=['inchikey14', 'in_enveda180', 'in_np_examples'])
    q = pd.read_parquet(SRC / 's3_pairs_s7.parquet', columns=['q']).q.unique()
    hold = set(sm.inchikey14.values[q]) | set(sm.inchikey14[sm.in_np_examples])
    (PAY / 'holdout_ik14.txt').write_text('\n'.join(sorted(hold)) + '\n', encoding='utf-8')
    cols = ['ingest_lib', 'inchikey14', 'normalized_smiles', 'adduct', 'precursor_mz', 'collision_energy_orig', 'ms2_mzs', 'ms2_normalized_intensities']
    out = dict(lib=[], row=[], smiles=[], ik14=[], ion=[], precursor=[], ce=[], mz=[], it=[])
    stats = dict(rows_seen=0, unsupported_adduct=0, not_single_energy=0, few_peaks=0, kept=0)
    base = 0
    pf = pq.ParquetFile(ROOT / 'data' / 'train.parquet')
    for b in pf.iter_batches(batch_size=100_000, columns=cols):
        d = b.to_pandas()
        d['row'] = np.arange(base, base + len(d))
        base += len(d)
        d = d[d.ingest_lib.isin(LIBS)]
        if not len(d):
            continue
        stats['rows_seen'] += len(d)
        d = d.assign(ion=d.adduct.replace(AMAP))
        ok = d.ion.isin(IONS)
        stats['unsupported_adduct'] += int((~ok).sum())
        d = d[ok]
        for r in d.itertuples(index=False):
            if mode == 'smoke' and h(r.normalized_smiles) % 360 and not (r.inchikey14 in hold and h(r.normalized_smiles) % 60 == 0):
                continue
            ces = sorted({abs(float(x)) for x in re.findall(r'\d+\.?\d*', r.collision_energy_orig or '')})
            if len(ces) != 1:
                stats['not_single_energy'] += 1
                continue
            mz = np.asarray(r.ms2_mzs, float)
            it = np.asarray(r.ms2_normalized_intensities, float)
            k = (mz <= r.precursor_mz + 1) & (it > 0) & np.isfinite(mz) & np.isfinite(it)
            mz, it = mz[k], it[k]
            if len(mz) < 3:
                stats['few_peaks'] += 1
                continue
            it = it / it.max()
            o = np.argsort(-it)[:KEEP]
            out['lib'].append(r.ingest_lib); out['row'].append(int(r.row)); out['smiles'].append(r.normalized_smiles); out['ik14'].append(r.inchikey14)
            out['ion'].append(r.ion); out['precursor'].append(float(r.precursor_mz)); out['ce'].append('%.0f' % ces[0])
            out['mz'].append(mz[o].astype(np.float32)); out['it'].append(it[o].astype(np.float32))
            stats['kept'] += 1
    t = pa.table({'lib': out['lib'], 'row': out['row'], 'smiles': out['smiles'], 'ik14': out['ik14'], 'ion': out['ion'], 'precursor': out['precursor'],
                  'ce': out['ce'], 'mz': pa.array(out['mz'], type=pa.list_(pa.float32())), 'it': pa.array(out['it'], type=pa.list_(pa.float32()))})
    p = PAY / f'slim_{mode}.parquet'
    pq.write_table(t, p, compression='zstd')
    df = t.select(['lib', 'ik14', 'ion', 'ce']).to_pandas()
    stats.update(molecules=int(df.ik14.nunique()), holdout_molecules_total=len(hold), holdout_molecules_in_file=int(df.ik14[df.ik14.isin(hold)].nunique()),
                 by_lib=df.lib.value_counts().to_dict(), by_ion=df.ion.value_counts().head(8).to_dict(), by_ce=df.ce.value_counts().head(8).to_dict(),
                 bytes=p.stat().st_size)
    (PAY / f'slim_{mode}.json').write_text(json.dumps(stats, indent=1), encoding='utf-8')
    print(json.dumps(stats, indent=1))


if __name__ == '__main__':
    main()
