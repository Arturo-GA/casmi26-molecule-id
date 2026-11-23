"""MIST-FT: training table for the pod (competition timsTOF spectra only; no credentials).

    .venv/Scripts/python.exe -X utf8 experiments/mist_ft_20261123/prep_local.py
Keeps the spectra of enveda-180 and enveda-np-examples whose adduct MIST can represent (positive mode), any collision
energy (single or merged), the 128 most intense peaks (max-normalised). Structure = official normal form.
  payload/mist_slim.parquet   row, lib, ik14, smiles, adduct, precursor, ce, fold, mz, it
  payload/mist_slim.json      counts
Fold: Murcko scaffold; every scaffold that contains a molecule of the ICE-FT hold-out goes to test, 2 % of the other
scaffolds to validation (same hash as the ICE-FT dataset builder).
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog('rdApp.*')
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PAY = HERE / 'payload'
ADDUCTS = {'[M+H]+', '[M+Na]+', '[M+K]+', '[M+NH4]+', '[M-H2O+H]+', '[M-2H2O+H]+'}
LIBS = ('enveda-180', 'enveda-np-examples')
KEEP = 128


def H(s):
    return int(hashlib.blake2b(s.encode(), digest_size=8).hexdigest(), 16)


def main():
    PAY.mkdir(exist_ok=True)
    hold = {x.strip() for x in open(ROOT / 'experiments' / 'ice_ft_own_20261123' / 'payload' / 'holdout_ik14.txt') if x.strip()}
    cols = ['ingest_lib', 'inchikey14', 'normalized_smiles', 'adduct', 'precursor_mz', 'collision_energy_orig', 'ms2_mzs', 'ms2_normalized_intensities']
    out = dict(row=[], lib=[], ik14=[], smiles=[], adduct=[], precursor=[], ce=[], mz=[], it=[])
    stats = dict(rows_seen=0, unsupported_adduct=0, few_peaks=0, kept=0)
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
        ok = d.adduct.isin(ADDUCTS)
        stats['unsupported_adduct'] += int((~ok).sum())
        for r in d[ok].itertuples(index=False):
            mz = np.asarray(r.ms2_mzs, float)
            it = np.asarray(r.ms2_normalized_intensities, float)
            k = (mz <= r.precursor_mz + 1) & (it > 0) & np.isfinite(mz) & np.isfinite(it)
            mz, it = mz[k], it[k]
            if len(mz) < 1 or not isinstance(r.normalized_smiles, str):
                stats['few_peaks'] += 1
                continue
            it = it / it.max()
            o = np.argsort(-it)[:KEEP]
            out['row'].append(int(r.row)); out['lib'].append(r.ingest_lib); out['ik14'].append(r.inchikey14); out['smiles'].append(r.normalized_smiles)
            out['adduct'].append(r.adduct); out['precursor'].append(float(r.precursor_mz)); out['ce'].append(str(r.collision_energy_orig))
            out['mz'].append(mz[o].astype(np.float64)); out['it'].append(it[o].astype(np.float32))
            stats['kept'] += 1
    mol = pd.DataFrame({'ik14': out['ik14'], 'smiles': out['smiles']}).drop_duplicates('ik14')
    scaf = {}
    for r in mol.itertuples(index=False):
        m = Chem.MolFromSmiles(r.smiles)
        scaf[r.ik14] = (MurckoScaffold.MurckoScaffoldSmiles(mol=m) if m is not None else '') or r.ik14
    forced = {scaf[k] for k in mol.ik14 if k in hold}
    fold_of = {k: ('test' if s in forced else ('val' if H(s) % 1000 < 20 else 'train')) for k, s in scaf.items()}
    fold = [fold_of[k] for k in out['ik14']]
    t = pa.table({'row': out['row'], 'lib': out['lib'], 'ik14': out['ik14'], 'smiles': out['smiles'], 'adduct': out['adduct'], 'precursor': out['precursor'],
                  'ce': out['ce'], 'fold': fold, 'mz': pa.array(out['mz'], type=pa.list_(pa.float64())), 'it': pa.array(out['it'], type=pa.list_(pa.float32()))})
    p = PAY / 'mist_slim.parquet'
    pq.write_table(t, p, compression='zstd')
    df = t.select(['lib', 'ik14', 'adduct', 'ce', 'fold']).to_pandas()
    tr, te = set(df.ik14[df.fold != 'test']), set(df.ik14[df.fold == 'test'])
    assert not (tr & te) and not ({scaf[k] for k in tr} & {scaf[k] for k in te})
    assert not (tr & hold)
    stats.update(molecules=int(df.ik14.nunique()), spectra_by_fold=df.fold.value_counts().to_dict(), molecules_by_fold=df.groupby('fold').ik14.nunique().to_dict(),
                 holdout_molecules_in_file=int(len(te & hold)), by_lib=df.lib.value_counts().to_dict(), by_adduct=df.adduct.value_counts().to_dict(),
                 by_ce=df.ce.value_counts().head(8).to_dict(), bytes=p.stat().st_size)
    (PAY / 'mist_slim.json').write_text(json.dumps(stats, indent=1), encoding='utf-8')
    print(json.dumps(stats, indent=1))


if __name__ == '__main__':
    main()
