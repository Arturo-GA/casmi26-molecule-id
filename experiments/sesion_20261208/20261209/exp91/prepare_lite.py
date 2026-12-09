"""EXP91 payload, rebuilt from train.parquet (the C0 sigbench cache is gone). Same rules as C0 prepare.py steps 2-6:
enveda-180 (timsTOF) single-energy spectra with the test adducts; reserve without siblings of the evaluation panels
(same InChIKey14, same Murcko scaffold, or Morgan-2 Tanimoto >= 0.7); identities valid for GLACIER; 2 % of
scaffolds as validation (seed 20261207); units (identity, adduct) in a fixed shuffled order.
Excluded panels here: the 357 evaluation queries (Rypar, CIeaD, Myco, MFSA, Myco-ext) AND the enveda-np-examples
molecules (public NP examples, used as the out-of-distribution check).
Writes exp91/payload/train_spectra.parquet (unit, order, split, smiles, formula, ik14, adduct, ce, precursor, mz, it)
and exp91/payload/prepare.json.
"""
import hashlib, json, sys, time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog('rdApp.*')
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TRAIN = Path(r'C:\casmi_data\competitions\enveda-CASMI26-molecule-id-mass-spectra\train.parquet')
OUT = HERE / 'payload'
SEED = 20261207
MSPRED = {'[M+H]+': '[M+H]+', '[M-H]-': '[M-H]-', '[M+CH2O2-H]-': '[M+CHO2]-', '[M+Na]+': '[M+Na]+',
          '[M+NH4]+': '[M+NH4]+', '[M+Cl]-': '[M+Cl]-', '[M+K]+': '[M+K]+'}
VALID = {'C', 'N', 'P', 'O', 'S', 'Si', 'I', 'H', 'Cl', 'F', 'Br', 'B', 'Se', 'Fe', 'Co', 'As', 'Na', 'K'}
TANI_SIB, VAL_SHARE = 0.7, 0.02
T0 = time.time()
GEN = None


def log(m):
    print(f'[{time.time() - T0:7.1f}s] {m}', flush=True)


def ident(smi):
    global GEN
    if GEN is None:
        GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    m = Chem.MolFromSmiles(smi) if isinstance(smi, str) and smi else None
    if m is None:
        return 'parse', '', None
    if any(a.GetSymbol() not in VALID for a in m.GetAtoms()):
        return 'element', '', None
    if len(Chem.GetMolFrags(m)) != 1:
        return 'fragments', '', None
    if Chem.GetFormalCharge(m) != 0:
        return 'charge', '', None
    if m.GetNumHeavyAtoms() > 100:
        return 'heavy>100', '', None
    try:
        sc = MurckoScaffold.MurckoScaffoldSmiles(mol=m)
    except Exception:
        sc = ''
    return 'ok', sc, GEN.GetFingerprint(m).ToBinary()


def panel_smiles():
    smi = []
    for f in ('exp03/panel/labels.json', 'exp03/panel/ciead/labels.json', 'exp07/myco_panel/labels.json',
              'exp29/labels.json', 'exp83/panel/labels.json'):
        smi += [r['smiles'] for r in json.loads((ROOT / f).read_bytes())]
    npx = pq.read_table(TRAIN, columns=['normalized_smiles'], filters=[('ingest_lib', '=', 'enveda-np-examples')]).column(0).to_pylist()
    return smi, sorted(set(npx))


def main():
    OUT.mkdir(exist_ok=True)
    rep = dict(seed=SEED)
    cols = ['normalized_smiles', 'inchikey14', 'molecular_formula', 'adduct', 'precursor_mz', 'collision_energy_ev',
            'ms2_mzs', 'ms2_normalized_intensities']
    t = pq.read_table(TRAIN, columns=cols, filters=[('ingest_lib', '=', 'enveda-180')])
    meta = t.select(['normalized_smiles', 'inchikey14', 'molecular_formula', 'adduct', 'precursor_mz']).to_pandas()
    ce = t.column('collision_energy_ev').to_pylist()
    meta['ce_n'] = [len(c) if c is not None else 0 for c in ce]
    meta['ce'] = [float(c[0]) if c else np.nan for c in ce]
    meta = meta[meta.adduct.isin(MSPRED) & (meta.ce_n == 1)]
    log(f'enveda-180 single-energy test-adduct spectra {len(meta)}, identities {meta.inchikey14.nunique()}')
    ids = meta.drop_duplicates('inchikey14')[['inchikey14', 'normalized_smiles', 'molecular_formula']].reset_index(drop=True)
    with Pool(14) as pw:
        info = pw.map(ident, ids.normalized_smiles.tolist(), chunksize=500)
    ids['why'] = [i[0] for i in info]; ids['scaf'] = [i[1] or k for i, k in zip(info, ids.inchikey14)]
    fps = [i[2] for i in info]
    psmi, npx = panel_smiles()
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    pm = [Chem.MolFromSmiles(s) for s in psmi + npx]
    pm = [m for m in pm if m is not None]
    from metric_key_shim import key14
    pkeys = {key14(m) for m in pm}
    pscaf = set()
    for m in pm:
        try:
            pscaf.add(MurckoScaffold.MurckoScaffoldSmiles(mol=m))
        except Exception:
            pass
    pscaf.discard('')
    pfp = [gen.GetFingerprint(m) for m in pm]
    ok = ids.why.eq('ok').to_numpy()
    idx = np.flatnonzero(ok)
    bv = [DataStructs.ExplicitBitVect(fps[i]) for i in idx]
    near = np.zeros(len(ids), bool)
    for f in pfp:
        s = np.array(DataStructs.BulkTanimotoSimilarity(f, bv))
        near[idx[s >= TANI_SIB]] = True
    out = ids.inchikey14.isin(pkeys).to_numpy() | ids.scaf.isin(pscaf).to_numpy() | near
    rep['reserve'] = dict(identities=int((ok & ~out).sum()), excluded_sibling=int((ok & out).sum()),
                          invalid=ids.why[~ok].value_counts().astype(int).to_dict(), panel_molecules=len(pm))
    log(f"reserve {rep['reserve']}")
    keep = ids[ok & ~out].reset_index(drop=True)
    rng = np.random.default_rng(SEED)
    uniq = np.array(sorted(set(keep.scaf)))
    val_sc = set(uniq[rng.permutation(len(uniq))[:int(round(VAL_SHARE * len(uniq)))]].tolist())
    keep['split'] = np.where(keep.scaf.isin(val_sc), 'val', 'train')
    order_ids = keep.inchikey14.to_numpy()[rng.permutation(len(keep))]
    rank = {k: i for i, k in enumerate(order_ids)}
    sel = meta[meta.inchikey14.isin(set(keep.inchikey14))].copy()
    sel['row'] = sel.index.values
    sel['add_ms'] = sel.adduct.map(MSPRED)
    units = sel.groupby(['inchikey14', 'add_ms']).size().reset_index(name='n')
    units['r'] = units.inchikey14.map(rank)
    units = units.sort_values(['r', 'add_ms']).reset_index(drop=True)
    units['order'] = np.arange(len(units)); units['unit'] = [f'u{i:06d}' for i in units.order]
    units = units.merge(keep[['inchikey14', 'split', 'normalized_smiles', 'molecular_formula']], on='inchikey14')
    rep['units'] = dict(total=int(len(units)), by_adduct=units.add_ms.value_counts().astype(int).to_dict(),
                        val=int((units.split == 'val').sum()))
    log(f"units {rep['units']}")
    sel = sel.merge(units[['inchikey14', 'add_ms', 'unit', 'order', 'split', 'normalized_smiles', 'molecular_formula']],
                    on=['inchikey14', 'add_ms'], suffixes=('_x', ''))
    sel = sel.sort_values(['order', 'ce', 'row']).reset_index(drop=True)
    mzc, itc = t.column('ms2_mzs'), t.column('ms2_normalized_intensities')
    mzs, its, good = [], [], []
    for r, p in zip(sel.row.values, sel.precursor_mz.values):
        mz = np.asarray(mzc[int(r)].as_py(), np.float32); it = np.asarray(itc[int(r)].as_py(), np.float32)
        k = (it > 0) & (mz <= p + 2.0)
        mz, it = mz[k], it[k]
        good.append(len(mz) > 0)
        if len(mz):
            it = it / it.max()
        mzs.append(mz); its.append(it)
    good = np.array(good)

    def lc(ch):
        off = np.zeros(len(ch) + 1, np.int64); np.cumsum([len(c) for c in ch], out=off[1:])
        return pa.LargeListArray.from_arrays(pa.array(off), pa.array(np.concatenate(ch).astype(np.float32)))
    tbl = pa.table({'unit': sel.unit.values, 'order': sel.order.values.astype(np.int64), 'split': sel.split.values,
                    'smiles': sel.normalized_smiles.values, 'formula': sel.molecular_formula.values,
                    'ik14': sel.inchikey14.values, 'adduct': sel.add_ms.values, 'ce': sel.ce.values.astype(np.float64),
                    'precursor': sel.precursor_mz.values.astype(np.float64), 'mz': lc(mzs), 'it': lc(its)}).filter(pa.array(good))
    pq.write_table(tbl, OUT / 'train_spectra.parquet', compression='zstd')
    rep['train_spectra'] = dict(rows=int(tbl.num_rows), dropped_empty=int((~good).sum()),
                                ce=pd.Series(sel.ce[good]).round(1).value_counts().astype(int).to_dict())
    (OUT / 'prepare.json').write_text(json.dumps(rep, indent=1), encoding='utf-8')
    log(f"written {rep['train_spectra']}")


if __name__ == '__main__':
    main()
