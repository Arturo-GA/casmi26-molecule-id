"""C0 pod: write an ms-pred spectrum dataset from payload train_spectra.parquet (run from the ms-pred checkout).

    build_dataset.py --spectra in/train_spectra.parquet --name c0 --max-order N

Units with order < N (the order is the protocol's: identities shuffled with seed 20261207, all their units; about 2 %
are validation scaffolds). Writes data/spec_datasets/<name>/:
  spec_files.hdf5   one '<unit>.ms' text per unit in the repository's format (header lines, a blank line, then one
                    '>collision <ce> eV' block per spectrum; ms-pred itself sums blocks with the same energy)
  labels.tsv        dataset, spec, ionization, formula, smiles, inchikey, instrument (QTOF), collision_energies,
                    precursor (median observed precursor m/z of the unit), collision_imputed
  splits/split.tsv  spec, Fold_0 (train | val)
  build.json        counts
Written with ms_pred.common.HDF5Dataset.write_str, the repository's own writer.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq

import ms_pred.common as common


def fmt_ce(v):
    v = float(v)
    return str(int(v)) if v.is_integer() else str(v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--spectra', required=True)
    ap.add_argument('--name', required=True)
    ap.add_argument('--max-order', type=int, required=True)
    a = ap.parse_args()
    t0 = time.time()
    t = pq.read_table(a.spectra)
    t = t.filter(pc.less(t['order'], a.max_order))
    meta = t.drop(['mz', 'it']).to_pandas()
    mzc, itc = t['mz'].combine_chunks(), t['it'].combine_chunks()
    off = np.asarray(mzc.offsets)
    mzv, itv = np.asarray(mzc.values), np.asarray(itc.values)
    assert (np.asarray(itc.offsets) == off).all()
    d = common.get_data_dir(a.name)
    (d / 'splits').mkdir(parents=True, exist_ok=True)
    h5 = common.HDF5Dataset(d / 'spec_files.hdf5', mode='w')
    labels, split = [], []
    n_spec = 0
    units = meta.unit.values
    starts = np.flatnonzero(np.r_[True, units[1:] != units[:-1]])
    ends = np.r_[starts[1:], len(units)]
    assert len(set(units[starts])) == len(starts), 'rows of a unit must be contiguous'
    for s, e in zip(starts, ends):
        r = meta.iloc[s]
        head = '\n'.join([f'#compound {r.unit}', f'#formula {r.formula}', f'#parentmass {float(np.median(meta.precursor.values[s:e])):.6f}',
                          f'#ionization {r.adduct}', f'#InChiKey {r.ik14}', f'#smiles {r.smiles}', '#instrumentation QTOF'])
        blocks = []
        for i in range(s, e):
            mz, it = mzv[off[i]:off[i + 1]], itv[off[i]:off[i + 1]]
            peaks = '\n'.join(f'{float(m):.6f} {float(x):.6f}' for m, x in zip(mz, it))
            blocks.append(f'>collision {fmt_ce(meta.ce.values[i])} eV\n{peaks}')
            n_spec += 1
        h5.write_str(f'{r.unit}.ms', head + '\n\n' + '\n\n'.join(blocks) + '\n')
        ces = sorted({float(x) for x in meta.ce.values[s:e]})
        labels.append(dict(dataset='enveda180', spec=r.unit, ionization=r.adduct, formula=r.formula, smiles=r.smiles,
                           inchikey=r.ik14, instrument='QTOF', collision_energies=str([fmt_ce(x) for x in ces]),
                           precursor=float(np.median(meta.precursor.values[s:e])), collision_imputed=False))
        split.append(dict(spec=r.unit, Fold_0=r.split))
    h5.close()
    lab = pd.DataFrame(labels)
    lab.to_csv(d / 'labels.tsv', sep='\t', index=False)
    pd.DataFrame(split).to_csv(d / 'splits' / 'split.tsv', sep='\t', index=False)
    rep = dict(name=a.name, max_order=a.max_order, units=len(lab), spectra=n_spec,
               split=pd.Series([x['Fold_0'] for x in split]).value_counts().to_dict(),
               adducts=lab.ionization.value_counts().to_dict(), seconds=round(time.time() - t0, 1))
    (d / 'build.json').write_text(json.dumps(rep, indent=1), encoding='utf-8')
    print(json.dumps(rep), flush=True)


if __name__ == '__main__':
    main()
