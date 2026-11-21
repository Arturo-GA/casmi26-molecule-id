"""S1a: structural features for every train structure (one row per inchikey14).

Output: results/struct_meta.parquet (ik14, smiles, formula, scaffold, in_enveda180) and results/struct_X.npy
"""
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / 'results'
NBITS = 1024

SMARTS = {
    'cooh': '[CX3](=O)[OX2H1,OX1-]',
    'phenol': '[c][OX2H1]',
    'alkoh': '[CX4][OX2H1]',
    'amine1': '[NX3;H2;!$(NC=[O,S,N]);!$(N-a);!$(NS=O)]',
    'amine2': '[NX3;H1;!$(NC=[O,S,N]);!$(N-a);!$(NS=O)]',
    'amine3': '[NX3;H0;!$(NC=[O,S,N]);!$(N-a);!$(NS=O);!$(N=*)]',
    'aniline': '[NX3;!$(NC=[O,S,N]);$(N-a)]',
    'arom_n': '[nX2]',
    'arom_nh': '[nX3;H1]',
    'amide': '[NX3][CX3](=[OX1])[#6]',
    'urea_carbamate': '[NX3][CX3](=[OX1])[N,O]',
    'ester': '[#6][CX3](=O)[OX2H0][#6]',
    'ether': '[OD2]([#6])[#6]',
    'ketone': '[#6][CX3](=O)[#6]',
    'aldehyde': '[CX3H1](=O)[#6]',
    'sulfonamide': '[SX4](=O)(=O)[NX3]',
    'sulfonyl_o': '[SX4](=O)(=O)[OX2H1,OX1-,OX2]',
    'nitro': '[NX3+](=O)[O-]',
    'nitrile': '[CX2]#[NX1]',
    'quat_n': '[NX4+,nX3+;!$([N+][O-])]',
    'guanidine': '[NX3][CX3](=[NX2])[NX3]',
    'amidine_imine': '[CX3]=[NX2]',
    'acetal': '[CX4]([OX2])[OX2]',
    'thio': '[SX2]',
    'imide_acid_nh': '[NX3H1]([CX3]=O)[CX3]=O',
    'tetrazole': 'c1nnn[nH]1',
    'halogen': '[F,Cl,Br,I]',
    'enol_ketone': '[CX3]=[CX3][OX2H1]',
    'phosph': '[PX4](=O)',
    'n_oxide': '[N+,n+][O-]',
}
ELEMS = ['C', 'N', 'O', 'S', 'P', 'F', 'Cl', 'Br', 'I']
DESC = ['MolWt', 'MolLogP', 'TPSA', 'NumHDonors', 'NumHAcceptors', 'NumRotatableBonds', 'RingCount',
        'NumAromaticRings', 'FractionCSP3', 'HeavyAtomCount', 'NumAliphaticRings', 'NumHeteroatoms',
        'MolMR', 'BalabanJ', 'LabuteASA']
FEATURE_NAMES = DESC + ['formal_charge', 'n_H'] + ['el_' + e for e in ELEMS] + ['fg_' + k for k in SMARTS]

_pat = None


def _init():
    global _pat
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.*')
    _pat = {k: Chem.MolFromSmarts(v) for k, v in SMARTS.items()}
    assert all(p is not None for p in _pat.values())


def feat(smi):
    from rdkit import Chem
    from rdkit.Chem import Descriptors, rdFingerprintGenerator
    from rdkit.Chem.Scaffolds import MurckoScaffold
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=NBITS)
    fp = np.zeros(NBITS, dtype=np.uint8)
    for b in gen.GetFingerprint(m).GetOnBits():
        fp[b] = 1
    d = []
    for name in DESC:
        try:
            v = float(getattr(Descriptors, name)(m))
        except Exception:  # noqa: BLE001
            v = np.nan
        d.append(v)
    d.append(float(Chem.GetFormalCharge(m)))
    d.append(float(sum(a.GetTotalNumHs() for a in m.GetAtoms())))
    cnt = {}
    for a in m.GetAtoms():
        cnt[a.GetSymbol()] = cnt.get(a.GetSymbol(), 0) + 1
    d += [float(cnt.get(e, 0)) for e in ELEMS]
    d += [float(len(m.GetSubstructMatches(p))) for p in _pat.values()]
    try:
        scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=m)
    except Exception:  # noqa: BLE001
        scaf = ''
    return fp, np.array(d, dtype=np.float32), scaf


def main():
    t0 = time.time()
    tb = pq.read_table(ROOT / 'data' / 'train.parquet',
                       columns=['ingest_lib', 'inchikey14', 'normalized_smiles', 'molecular_formula']).to_pandas()
    env = set(tb.loc[tb.ingest_lib == 'enveda-180', 'inchikey14'])
    npx = set(tb.loc[tb.ingest_lib == 'enveda-np-examples', 'inchikey14'])
    u = tb.drop_duplicates('inchikey14')[['inchikey14', 'normalized_smiles', 'molecular_formula']].reset_index(drop=True)
    print('unique ik14', len(u), f'{time.time() - t0:.0f}s', flush=True)
    with Pool(10, initializer=_init) as pool:
        res = pool.map(feat, u.normalized_smiles.tolist(), chunksize=2000)
    ok = np.array([r is not None for r in res])
    print('parsed', ok.sum(), 'of', len(ok), f'{time.time() - t0:.0f}s', flush=True)
    u = u[ok].reset_index(drop=True)
    res = [r for r in res if r is not None]
    fp = np.stack([r[0] for r in res])
    ds = np.stack([r[1] for r in res])
    u['scaffold'] = [r[2] for r in res]
    u['in_enveda180'] = u.inchikey14.isin(env)
    u['in_np_examples'] = u.inchikey14.isin(npx)
    u.to_parquet(OUT / 'struct_meta.parquet')
    np.save(OUT / 'struct_fp.npy', fp)
    np.save(OUT / 'struct_desc.npy', ds)
    (OUT / 'struct_desc_names.txt').write_text('\n'.join(FEATURE_NAMES), encoding='utf-8')
    print('done', fp.shape, ds.shape, f'{time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
