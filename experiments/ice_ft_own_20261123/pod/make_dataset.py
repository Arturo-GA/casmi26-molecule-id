# ICE-FT, pod side: slim table -> ms-pred dataset folder (labels, split by Murcko scaffold, top-K peaks).
#   python make_dataset.py SLIM_PARQUET DATASET_NAME --holdout holdout_ik14.txt [--k 64] [--sqrt 1] [--val-permille 20]
# Run from the work directory: writes data/spec_datasets/<name>/{labels.tsv,splits/scaf.tsv,meta.tsv,raw_topk.npz}.
# The structure checks are the ones the public inference script applies (canonical form through InChI, supported
# elements, FragmentEngine builds). Every scaffold that contains a hold-out molecule goes to the test fold.
import argparse
import hashlib
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold

import ms_pred.common as common
from ms_pred.magma import fragmentation

RDLogger.DisableLog('rdApp.*')
EL = set(common.VALID_ELEMENTS)
IONS = set(common.ion2onehot_pos) & set(common.ion2mass)


def H(s):
    return int(hashlib.blake2b(s.encode(), digest_size=8).hexdigest(), 16)


def canon(smi):
    try:
        m = Chem.MolFromSmiles(smi)
        if m is None or not {a.GetSymbol() for a in m.GetAtoms()} <= EL:
            return None
        x = common.smiles_from_inchi(common.inchi_from_smiles(common.rm_stereo(smi)))
        if not x or '.' in x or common.is_charged(x):
            return None
        fragmentation.FragmentEngine(x, mol_str_canonicalized=True)
        m = Chem.MolFromSmiles(x)
        ik = Chem.MolToInchiKey(m)
        return x, ik, (MurckoScaffold.MurckoScaffoldSmiles(mol=m) or ik[:14]), common.form_from_smi(x)
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('slim')
    ap.add_argument('name')
    ap.add_argument('--holdout', required=True)
    ap.add_argument('--k', type=int, default=64)
    ap.add_argument('--sqrt', type=int, default=1)
    ap.add_argument('--val-permille', type=int, default=20)
    ap.add_argument('--workers', type=int, default=32)
    a = ap.parse_args()
    out = Path('data/spec_datasets') / a.name
    (out / 'splits').mkdir(parents=True, exist_ok=True)
    d = pd.concat([pq.read_table(p).to_pandas() for p in a.slim.split(',')], ignore_index=True)     # several tables: comma separated
    if 'instrument' not in d.columns:
        d['instrument'] = 'QTOF'                    # timsTOF rows: labelled QTOF, as the public fine-tune does
    d['instrument'] = d['instrument'].fillna('QTOF')
    n0 = len(d)
    d = d[d.ion.isin(IONS)].reset_index(drop=True)
    uniq = d.smiles.drop_duplicates().tolist()
    canon('CCO')                                   # creates rule caches before forking
    with Pool(a.workers) as pool:
        res = dict(zip(uniq, pool.map(canon, uniq, chunksize=200)))
    ok = d.smiles.map(lambda s: res[s] is not None).to_numpy()
    d = d[ok].reset_index(drop=True)
    K = a.k
    MZ = np.zeros((len(d), K), np.float32)
    IT = np.zeros((len(d), K), np.float32)
    keep = np.zeros(len(d), bool)
    for i, (mz, it) in enumerate(zip(d.mz, d.it)):
        mz = np.asarray(mz, np.float32)[:K]
        it = np.asarray(it, np.float32)[:K]
        if a.sqrt:
            it = np.sqrt(it)
        m = it > 0.001
        mz, it = mz[m], it[m]
        if len(mz) < 3:
            continue
        MZ[i, :len(mz)] = mz
        IT[i, :len(it)] = it
        keep[i] = True
    d = d[keep].reset_index(drop=True)
    MZ, IT = MZ[keep], IT[keep]
    for j, c in enumerate(['can', 'inchikey', 'scaffold', 'formula']):
        d[c] = d.smiles.map(lambda s, j=j: res[s][j])
    d['ik14c'] = d.inchikey.str[:14]
    d['spec'] = ['t%08d' % r for r in d.row]
    hold = {x.strip() for x in open(a.holdout) if x.strip()}
    is_hold = d.ik14.isin(hold) | d.ik14c.isin(hold)
    forced = set(d.scaffold[is_hold])
    h = d.scaffold.map(lambda s: H(s) % 1000)
    d['fold'] = np.where(d.scaffold.isin(forced), 'test', np.where(h < a.val_permille, 'val', 'train'))
    pd.DataFrame({'spec': d.spec, 'ionization': d.ion, 'formula': d.formula, 'smiles': d.can, 'inchikey': d.inchikey, 'instrument': d.instrument,
                  'precursor': d.precursor, 'collision_energies': d.ce.map(lambda c: str([c]))}).to_csv(out / 'labels.tsv', sep='\t', index=False)
    d[['spec', 'fold']].rename(columns={'fold': 'fold_0'}).to_csv(out / 'splits' / 'scaf.tsv', sep='\t', index=False)
    d[['spec', 'lib', 'row', 'ik14', 'ik14c', 'scaffold', 'fold', 'ce', 'ion', 'instrument']].to_csv(out / 'meta.tsv', sep='\t', index=False)
    print('by library and fold:', d.groupby(['lib', 'fold']).size().unstack(fill_value=0).to_dict('index'))
    np.savez(out / 'raw_topk.npz', spec=d.spec.to_numpy().astype('U'), mz=MZ, it=IT)
    tr, te = d[d.fold != 'test'], d[d.fold == 'test']
    leak_k = len(set(tr.ik14c) & set(te.ik14c))
    leak_s = len(set(tr.scaffold) & set(te.scaffold))
    print(f'rows in {n0} | supported ion {len(res)} unique structures | structure ok {int(ok.sum())} | with >=3 peaks {len(d)}')
    print('spectra', len(d), '| molecules', d.ik14c.nunique(), '| folds', d.fold.value_counts().to_dict(),
          '| molecules per fold', d.groupby('fold').ik14c.nunique().to_dict())
    print('hold-out molecules present', int(d.ik14c[is_hold].nunique()), '| key overlap train/test', leak_k, '| scaffold overlap train/test', leak_s)
    assert leak_k == 0 and leak_s == 0


if __name__ == '__main__':
    main()
