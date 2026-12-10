"""EXP95: Engine-1 (analog_gen) parent-count coverage on the 0.531 omissions of the 357 panel.

For every query whose truth is NOT in the 0.531 top 25, generate analogs with the notebook's own
analog_core/analog_gen from parent sets of different size and check whether the truth's InChIKey14 is generated:
  K12  = notebook default (TOP_NEIGHBOURS=12 spectral neighbours)
  K30, K60 = more spectral neighbours (same scoring/thresholds)
  SELF = the query's own 0.531 top-25 used as parents (delta = query mass - parent mass)
  CTRL30 = 30 random library structures whose mass shift is an admissible edit path (no spectral evidence)
Library = competition train without enveda-180 (exp92 copy, NP-free), as in the notebook.
Output: exp95/coverage.json, coverage_rows.csv
"""
import json, os, pickle, random, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SRC = ROOT / 'baseline/kaggle_v1/source_decoded'
sys.path.insert(0, str(SRC))
import analog_core as ac  # noqa: E402
from analog_gen import edit_paths, generate  # noqa: E402
from rdkit import Chem  # noqa: E402
from rdkit.Chem.Descriptors import ExactMolWt  # noqa: E402

TRAIN = ROOT / 'exp92/np_input/comp/train.parquet'
LIBP = HERE / 'lib.pkl'
PANELS = {'rypar': ('exp03/panel', 'exp03/base531/results'), 'ciead': ('exp03/panel/ciead', 'exp03/base531/ciead/results'),
          'myco': ('exp07/myco_panel', 'exp07/base531/results')}
LIB = None


def load_lib():
    if LIBP.exists():
        return pickle.loads(LIBP.read_bytes())
    t = time.time()
    lib = ac.library_from_parquet(str(TRAIN))
    LIBP.write_bytes(pickle.dumps(lib))
    print('library', len(lib.prec), 'spectra', len(lib.structs), 'structs', round(time.time() - t), 's', flush=True)
    return lib


def qspecs_of(df):
    out = {}
    df = df.sort_values('base_peak_intensity', ascending=False) if 'base_peak_intensity' in df else df
    for r in df.itertuples(index=False):
        m, i = ac.top_peaks(r.ms2_mzs, r.ms2_normalized_intensities, r.precursor_mz)
        if len(m) >= 3:
            out.setdefault(r.molecule_id, []).append((r.adduct, float(r.precursor_mz), m, i))
    return out


def gen_from(parents):
    """parents: [(smiles, delta)] -> set of ik14."""
    keys, cache = set(), {}
    for smi, d in parents:
        for path in edit_paths(d, 0.006):
            for s in generate(smi, path):
                if s not in cache:
                    cache[s] = ac.ik14(s)
                if cache[s]:
                    keys.add(cache[s])
    return keys


def init():
    global LIB
    LIB = load_lib()
    LIB.smass = LIB.structs.mass.to_numpy()


def work(task):
    mid, q, base_smiles, truth = task
    t0 = time.time()
    res = dict(mid=mid, truth=truth, n_spec=len(q))
    mt = next((p - ac.ADDUCT_MASS[a] for a, p, _, _ in q if a in ac.ADDUCT_MASS), None)
    if mt is None:
        return res
    old = ac.TOP_NEIGHBOURS
    nb60 = []
    try:
        ac.TOP_NEIGHBOURS = 60
        nb60 = ac.neighbours(LIB, q)
    finally:
        ac.TOP_NEIGHBOURS = old
    sm = LIB.structs.smiles
    for k in (12, 30, 60):
        nb = nb60[:k]
        g = gen_from([(sm[s], d) for s, sc, nm, d in nb])
        res[f'K{k}'] = truth in g
        res[f'K{k}_n'] = len(g)
        res[f'K{k}_parents'] = len(nb)
    # truth directly among neighbour parents (exact library structure)?
    res['parent_is_truth'] = any(LIB.structs.ik14[s] == truth for s, *_ in nb60)
    selfp = []
    for s in base_smiles[:25]:
        m = Chem.MolFromSmiles(s)
        if m is not None:
            selfp.append((s, mt - ExactMolWt(m)))
    g = gen_from(selfp)
    res['SELF'], res['SELF_n'] = truth in g, len(g)
    rng = random.Random(hash(mid) & 0xffff)
    ok = np.zeros(len(LIB.smass), bool)
    for d in ac.DELTAS:
        ok |= np.abs((mt - LIB.smass) - d) <= max(0.006, 1e-5 * mt)
    pool = np.flatnonzero(ok)
    pick = rng.sample(list(pool), min(30, len(pool))) if len(pool) else []
    g = gen_from([(sm[s], mt - LIB.smass[s]) for s in pick])
    res['CTRL30'], res['CTRL30_n'], res['ctrl_pool'] = truth in g, len(g), int(len(pool))
    res['sec'] = round(time.time() - t0, 1)
    return res


def tasks():
    sys.path.insert(0, str(ROOT / 'exp53'))
    T = pd.read_csv(ROOT / 'exp93/tabla_357.csv', index_col=0)
    miss = set(T.index[T.baseline_rank == 0])
    if os.environ.get('E95_ALL'):
        miss = set(T.index)
    out = []
    for name, (pd_, rd) in PANELS.items():
        q = qspecs_of(pd.read_parquet(ROOT / pd_ / 'blind/casmi_blind_panel.parquet'))
        base = pd.read_csv(ROOT / rd / 'replay_ranked.csv', keep_default_na=False, dtype=str).set_index('molecule_id').smiles
        lab = {r['molecule_id']: r for r in json.loads((ROOT / pd_ / 'labels.json').read_bytes())}
        for mid in base.index:
            if mid in miss and mid in lab:
                out.append((mid, q.get(mid, []), base[mid].split(';'), ac.ik14(lab[mid]['smiles'])))
    P = ROOT / 'exp87/p63_out'
    base = pd.read_csv(P / 'submission_base0531.csv', dtype=str).set_index('molecule_id').smiles
    q = qspecs_of(pd.read_parquet(ROOT / 'exp83/replay/upload/casmi_blind_panel.parquet'))
    for lf in ('exp29/labels.json', 'exp83/panel/labels.json'):
        for r in json.loads((ROOT / lf).read_bytes()):
            if r['molecule_id'] in miss:
                out.append((r['molecule_id'], q.get(r['molecule_id'], []), base[r['molecule_id']].split(';'), ac.ik14(r['smiles'])))
    return out


if __name__ == '__main__':
    load_lib()
    tk = tasks()
    print('tasks', len(tk), flush=True)
    with Pool(int(os.environ.get('E95_W', 12)), initializer=init) as p:
        rows = []
        for i, r in enumerate(p.imap_unordered(work, tk)):
            rows.append(r)
            if i % 10 == 0:
                print(i, r.get('sec'), flush=True)
    D = pd.DataFrame(rows)
    D.to_csv(HERE / ('coverage_rows_all.csv' if os.environ.get('E95_ALL') else 'coverage_rows.csv'), index=False)
    s = {c: int(D[c].fillna(False).astype(bool).sum()) for c in ('K12', 'K30', 'K60', 'SELF', 'CTRL30', 'parent_is_truth') if c in D}
    s['n'] = len(D)
    s['any_K60_or_SELF'] = int((D.K60.fillna(False).astype(bool) | D.SELF.fillna(False).astype(bool)).sum())
    (HERE / 'coverage.json').write_text(json.dumps(s, indent=1))
    print(s)
