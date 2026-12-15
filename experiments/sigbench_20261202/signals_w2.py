"""Wave-2 CPU signals for sigbench_20261202 (ideas A05, B17, D22, E01, E02, E04, E05, E24).

Adduct chemistry (query-level ratio, centred on the corpus median, times a candidate property; evaluated
with global scaling as well, so the strength of the spectral evidence is kept):
  E01 [M+Cl]-   HCl loss ([M-H]-) vs surviving adduct, times acidity                      -> w2_cl
  E02 [M+HCOO]- HCOOH loss ([M-H]-) vs surviving adduct, times acidity                    -> w2_fa
                formate ion (m/z 44.998) vs [M-H]-, times acidity (expected sign negative) -> w2_fa_ion
  E04 [M+NH4]+  NH3 loss ([M+H]+) vs surviving adduct, times basicity (proton-affinity proxy) -> w2_nh4
  E05 [M+Na]+   share of fragment intensity at Na-retaining neutral losses, times O,O-chelation motifs -> w2_na
Library analog relations (top-30 spectral analogs of the query from the bench, self-match excluded):
  A05 formula families: share of analog weight (sim^2) whose formula differs from the candidate formula by a
      known biotransformation (0 included)                                                   -> w2_a05_form
      weighted Tanimoto to explained analogs only                                            -> w2_a05_tan
      weighted Tanimoto to unexplained analogs only (control)                                -> w2_a05_tanx
  B17 mass-shift histogram: analog weight sim^2 x log-frequency of its precursor shift in the corpus
                                                                                             -> w2_b17_tan
D22 positive-unlabelled "measured compound" prior: logistic model on the selected FPNet bits, train
    structures (fold-safe for F, panel groups excluded for P) vs a COCONUT-only sample         -> w2_pu
E24 biosynthetic typicality: leave-self-out pool frequency of the candidate's Morgan radius<=2 atom
    environments: minimum and mean log-frequency, minus the number of rare (<=2) environments
                                                                                -> w2_env_min, w2_env_mean, w2_env_rare
Nothing here is fitted on bench labels except the D22 model, which only uses structure membership in train.
"""
from __future__ import annotations

import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
AUX = HERE / 'data' / 'aux'
BENCH = HERE / 'data' / 'bench'
SIGCACHE = HERE / 'data' / 'signals'

# ------------------------------------------------------------------------------------------- adducts
HCL, HCOOH, NH3 = 35.976678, 46.005479, 17.026549
CL_ION, HCOO_ION, NA_ION = 34.969402, 44.998203, 22.989221
NA_LOSSES = [18.010565, 36.021129, 43.989829, 46.005479, 60.021129, 162.052824, 146.057909, 132.042259,
             176.032088, 27.994915, 32.026215, 44.026215]
FA_ADDUCTS = {'[M+CH2O2-H]-', '[M+HCOO]-', '[M+FA-H]-', '[M+HCOOH-H]-'}

PROP_SMARTS = {
    'cooh': '[CX3](=O)[OX2H1]',
    'phenol': 'c[OX2H]',
    'sulfo': '[SX4](=O)(=O)[OX2H1,OX1-]',
    'phospho': '[PX4](=O)[OX2H1,OX1-]',
    'vinyl_acid': '[OX2H][CX3]=[CX3][CX3]=O',
    'imide': '[CX3](=O)[NX3H][CX3](=O)',
    'amine_aliph': '[NX3;H2,H1,H0;!$(N[#6]=[O,S,N]);!$(N-a);!$(N-[SX4]);!$(N-N);!$(N-O);!$(N#*);!$(N=*)]',
    'n_arom_basic': '[nX2;r6,$(n1cncc1),$(n1ccnc1)]',
    'aniline': '[NX3;H2,H1;$(N-a);!$(N[#6]=O)]',
    'amide': '[NX3][CX3]=O',
    'amidine': '[NX3][CX3]=[NX2]',
    'arom_carbonyl': '[OX1]=c',
    'enone': '[CX3]=[CX3][CX3]=[OX1]',
    'diol12': '[OX2H][CX4][CX4][OX2H]',
    'bhydroxy_co': '[OX2H][#6]~[#6]=[OX1]',
    'catechol': 'c([OX2H]):c[OX2H]',
    'sugar': '[OX2][CX4;R]1[OX2;R][CX4;R][CX4;R][CX4;R][CX4;R]1',
}


def candidate_props(smiles_list):
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.*')
    pats = {k: Chem.MolFromSmarts(v) for k, v in PROP_SMARTS.items()}
    bad = [k for k, v in pats.items() if v is None]
    assert not bad, bad
    rows = []
    for s in smiles_list:
        m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        if m is None:
            rows.append(dict(acid=np.nan, basic=np.nan, chel=np.nan))
            continue
        n = {k: len(m.GetSubstructMatches(p)) for k, p in pats.items()}
        acid = 2 * n['cooh'] + n['phenol'] + 2 * n['sulfo'] + 2 * n['phospho'] + n['vinyl_acid'] + 0.5 * n['imide']
        basic = (3 * n['amine_aliph'] + 2 * n['n_arom_basic'] + n['aniline'] + n['amide'] + 3 * n['amidine']
                 + 0.8 * n['arom_carbonyl'] + 0.5 * n['enone'])
        chel = n['diol12'] + n['bhydroxy_co'] + 2 * n['sugar'] + n['cooh'] + n['catechol']
        rows.append(dict(acid=float(acid), basic=float(basic), chel=float(chel)))
    return pd.DataFrame(rows)


def _int_at(mz, it, target, tol_da=0.01, tol_ppm=15.0):
    tol = max(tol_da, target * tol_ppm * 1e-6)
    m = np.abs(mz - target) <= tol
    return float(it[m].max()) if m.any() else 0.0


def adduct_query_feats(spectra: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for r in spectra.itertuples(index=False):
        mz = np.asarray(r.mz, float)
        it = np.asarray(r.it, float)
        if len(mz) == 0 or not np.isfinite(r.prec):
            continue
        it = it / max(it.max(), 1e-12)
        ad = str(r.adduct)
        p = float(r.prec)
        d = dict(qid=r.qid)
        ip = _int_at(mz, it, p)
        if ad == '[M+Cl]-':
            im = _int_at(mz, it, p - HCL)
            d['cl_r'] = np.log((im + 0.02) / (ip + 0.02))
        elif ad in FA_ADDUCTS:
            im = _int_at(mz, it, p - HCOOH)
            d['fa_r'] = np.log((im + 0.02) / (ip + 0.02))
            d['fa_ion'] = np.log((_int_at(mz, it, HCOO_ION) + 0.02) / (im + 0.02))
        elif ad == '[M+NH4]+':
            ih = _int_at(mz, it, p - NH3)
            d['nh4_r'] = np.log((ih + 0.02) / (ip + 0.02))
        elif ad == '[M+Na]+':
            frag = mz < p - 0.5
            tot = it[frag].sum()
            if tot > 0:
                d['na_loss'] = sum(_int_at(mz, it, p - L) for L in NA_LOSSES) / tot
        if len(d) > 1:
            rows.append(d)
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).groupby('qid').mean()


def adduct_signals(c_sig: pd.DataFrame, spectra: pd.DataFrame) -> pd.DataFrame:
    t = time.time()
    qf = adduct_query_feats(spectra)
    uniq = pd.unique(c_sig.smiles.values)
    props = candidate_props(uniq)
    props.index = uniq
    P = props.reindex(c_sig.smiles.values)
    out = pd.DataFrame(index=c_sig.index)
    for col, prop, name in [('cl_r', 'acid', 'w2_cl'), ('fa_r', 'acid', 'w2_fa'), ('fa_ion', 'acid', 'w2_fa_ion'),
                            ('nh4_r', 'basic', 'w2_nh4'), ('na_loss', 'chel', 'w2_na')]:
        if col not in qf:
            out[name] = np.nan
            continue
        v = qf[col]
        r = (v - v.median()).reindex(c_sig.qid.values).values
        out[name] = r * P[prop].values
    out['w2_acid'] = P.acid.values
    out['w2_basic'] = P.basic.values
    out['w2_chel'] = P.chel.values
    print(f'  adduct signals ({time.time() - t:.0f}s): queries with Cl {qf.get("cl_r", pd.Series()).notna().sum()}, '
          f'FA {qf.get("fa_r", pd.Series()).notna().sum()}, NH4 {qf.get("nh4_r", pd.Series()).notna().sum()}, '
          f'Na {qf.get("na_loss", pd.Series()).notna().sum()}', flush=True)
    return out


# ------------------------------------------------------------------------------------------- formulas
ELEMS = ['C', 'H', 'N', 'O', 'P', 'S', 'F', 'Cl', 'Br', 'I', 'Si', 'B', 'Se', 'Na', 'K']
_EIDX = {e: i for i, e in enumerate(ELEMS)}
_FRE = re.compile(r'([A-Z][a-z]?)(\d*)')


def formula_vec(f):
    v = np.zeros(len(ELEMS), np.int32)
    if not isinstance(f, str):
        return v
    for e, n in _FRE.findall(f):
        if e in _EIDX:
            v[_EIDX[e]] += int(n) if n else 1
    return v


TRANSFORMS = ['', 'H2', 'O', 'CH2', 'C2H2O', 'C2H4', 'CO', 'CO2', 'H2O', 'CH2O', 'C6H10O5', 'C5H8O4', 'C6H10O4',
              'C6H8O6', 'C12H20O10', 'C11H18O9', 'C12H20O9', 'C5H8', 'C10H16', 'SO3', 'HPO3', 'NH', 'NH3', 'C9H6O2',
              'C9H6O3', 'C10H8O3', 'C7H4O4', 'C3H2O3', 'C4H4O3', 'C2H2', 'O2', 'CH2O2', 'C2H4O2', 'C7H4O', 'C8H6O3']


def transform_set():
    s = set()
    for t in TRANSFORMS:
        v = formula_vec(t)
        s.add(tuple(v)); s.add(tuple(-v))
    return s


# ------------------------------------------------------------------------------------------- analogs
def analog_signals(q: pd.DataFrame, c_sig: pd.DataFrame, workers: int = 6, top: int = 30) -> pd.DataFrame:
    import signals_fp as sp
    t = time.time()
    an = pd.read_parquet(BENCH / 'analogs.parquet')
    an = an[an['rank'] < top].copy()
    ts = pd.read_parquet(AUX / 'train_structs.parquet', columns=['sid', 'smiles', 'formula']).set_index('sid')
    an = an[an.sid.isin(ts.index)]
    an['abs_shift'] = np.round(np.abs(an['shift'].values), 2)
    vc = an.loc[an.sim >= 0.5, 'abs_shift'].value_counts()
    an['w_shift'] = np.log1p(vc.reindex(an.abs_shift.values).fillna(0).values) / np.log1p(vc.max())
    nb_sids = pd.unique(an.sid.values)
    nb_smiles = ts.smiles.reindex(nb_sids).values
    bits = str(AUX / 'fp_bits.npy')
    nbits = len(np.load(bits))
    fp_nb, ok_nb = sp.fingerprints(list(nb_smiles), bits, str(SIGCACHE), workers=workers)
    uniq = pd.unique(c_sig.smiles.values)
    fp_c, ok_c = sp.fingerprints(list(uniq), bits, str(SIGCACHE), workers=workers)
    nb_row = pd.Series(np.arange(len(nb_sids)), index=nb_sids)
    c_row = pd.Series(np.arange(len(uniq)), index=uniq)
    nb_form = {s: formula_vec(f) for s, f in zip(nb_sids, ts.formula.reindex(nb_sids).values)}
    tset = transform_set()
    out = np.full((len(c_sig), 5), np.nan)
    cpos = pd.Series(np.arange(len(c_sig)), index=c_sig.index)
    by_q = {k: v for k, v in an.groupby('qid')}
    print(f'  analog fingerprints ready ({time.time() - t:.0f}s): {len(nb_sids)} analog structures', flush=True)
    for qid, g in c_sig.groupby('qid', sort=False):
        a = by_q.get(qid)
        if a is None or len(a) == 0:
            continue
        ia = nb_row.reindex(a.sid.values).values
        okm = ok_nb[ia]
        a = a[okm]; ia = ia[okm]
        if len(a) == 0:
            continue
        Fa = np.unpackbits(fp_nb[ia], axis=1)[:, :nbits].astype(np.float32)
        ic = c_row.reindex(g.smiles.values).values
        Fc = np.unpackbits(fp_c[ic], axis=1)[:, :nbits].astype(np.float32)
        inter = Fc @ Fa.T
        tan = inter / np.maximum(Fc.sum(1)[:, None] + Fa.sum(1)[None, :] - inter, 1e-9)
        tan[~ok_c[ic]] = np.nan
        self_m = g.train_sid.values[:, None] == a.sid.values[None, :]
        w = a.sim.values[None, :] ** 2 * (~self_m)
        fa = np.stack([nb_form[s] for s in a.sid.values])
        fc = np.stack([formula_vec(f) for f in g.formula.values])
        expl = np.array([[tuple(x - y) in tset for y in fa] for x in fc])
        we = w * expl
        wx = w * (~expl)
        ws = w * a.w_shift.values[None, :]
        rows = cpos.reindex(g.index).values
        out[rows, 0] = we.sum(1) / np.maximum(w.sum(1), 1e-12)
        out[rows, 1] = np.where(we.sum(1) > 0, (we * tan).sum(1) / np.maximum(we.sum(1), 1e-12), 0.0)
        out[rows, 2] = np.where(wx.sum(1) > 0, (wx * tan).sum(1) / np.maximum(wx.sum(1), 1e-12), 0.0)
        out[rows, 3] = np.where(ws.sum(1) > 0, (ws * tan).sum(1) / np.maximum(ws.sum(1), 1e-12), 0.0)
        out[rows, 4] = (w * tan).sum(1) / np.maximum(w.sum(1), 1e-12)
    print(f'  analog signals done ({time.time() - t:.0f}s)', flush=True)
    return pd.DataFrame(out, index=c_sig.index, columns=['w2_a05_form', 'w2_a05_tan', 'w2_a05_tanx', 'w2_b17_tan',
                                                         'w2_ana_tan'])


# ------------------------------------------------------------------------------------------- D22 PU prior
def _logreg(Fp, Fn, epochs=3, batch=4096, lr=0.01, l2=1e-5, seed=0, nbits=None):
    """Minibatch Adam logistic regression on packed bit rows, balanced classes."""
    rng = np.random.default_rng(seed)
    w = np.zeros(nbits, np.float32); b = 0.0
    m = np.zeros_like(w); v = np.zeros_like(w); mb = vb = 0.0
    n = min(len(Fp), len(Fn))
    step = 0
    for ep in range(epochs):
        ip = rng.choice(len(Fp), n, replace=len(Fp) < n); ineg = rng.choice(len(Fn), n, replace=len(Fn) < n)
        idx = np.concatenate([np.stack([ip, np.ones(n, int)], 1), np.stack([ineg, np.zeros(n, int)], 1)])
        rng.shuffle(idx)
        for s in range(0, len(idx), batch):
            bi = idx[s:s + batch]
            Xp = Fp[bi[bi[:, 1] == 1, 0]]; Xn = Fn[bi[bi[:, 1] == 0, 0]]
            X = np.unpackbits(np.concatenate([Xp, Xn]), axis=1)[:, :nbits].astype(np.float32)
            y = np.concatenate([np.ones(len(Xp)), np.zeros(len(Xn))]).astype(np.float32)
            z = X @ w + b
            p = 1 / (1 + np.exp(-z))
            gz = (p - y) / len(y)
            gw = X.T @ gz + l2 * w; gb = gz.sum()
            step += 1
            m = 0.9 * m + 0.1 * gw; v = 0.999 * v + 0.001 * gw * gw
            mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
            c1 = 1 - 0.9 ** step; c2 = 1 - 0.999 ** step
            w -= lr * (m / c1) / (np.sqrt(v / c2) + 1e-8)
            b -= lr * (mb / c1) / (np.sqrt(vb / c2) + 1e-8)
    return w, b


def pu_prior(q: pd.DataFrame, c_sig: pd.DataFrame, workers: int = 6, n_neg: int = 120000) -> pd.Series:
    import signals_fp as sp
    t = time.time()
    bits = str(AUX / 'fp_bits.npy')
    nbits = len(np.load(bits))
    st = pd.read_parquet(AUX / 'structures.parquet', columns=['inchikey14', 'smiles', 'identity_group', 'fold_identity'])
    panel_groups = set(q.loc[q.panel == 'P', 'grp'].astype(int))
    st = st[~st.identity_group.isin(panel_groups)].drop_duplicates('inchikey14').reset_index(drop=True)
    pm = pd.read_parquet(AUX / 'pool_meta.parquet', columns=['smiles', 'src'])
    neg = pm[pm.src == 2].sample(n_neg, random_state=0).smiles.values
    fp_pos, ok_pos = sp.fingerprints(list(st.smiles.values), bits, str(SIGCACHE), workers=workers)
    fp_neg, ok_neg = sp.fingerprints(list(neg), bits, str(SIGCACHE), workers=workers)
    fp_neg = fp_neg[ok_neg]
    print(f'  PU fingerprints ready ({time.time() - t:.0f}s): pos {ok_pos.sum()} neg {len(fp_neg)}', flush=True)
    uniq = pd.unique(c_sig.smiles.values)
    fp_c, ok_c = sp.fingerprints(list(uniq), bits, str(SIGCACHE), workers=workers)
    c_row = pd.Series(np.arange(len(uniq)), index=uniq).reindex(c_sig.smiles.values).values
    qi = q.set_index('qid')
    qfold = qi.grp_fold.reindex(c_sig.qid.values).values
    qpanel = qi.panel.reindex(c_sig.qid.values).values
    out = np.full(len(c_sig), np.nan)

    def score(w, b, rows):
        res = np.full(len(rows), np.nan)
        for s in range(0, len(rows), 20000):
            ii = c_row[rows[s:s + 20000]]
            X = np.unpackbits(fp_c[ii], axis=1)[:, :nbits].astype(np.float32)
            r = X @ w + b
            r[~ok_c[ii]] = np.nan
            res[s:s + 20000] = r
        return res

    for k in list(range(5)) + ['P']:
        if k == 'P':
            pos = ok_pos
            rows = np.flatnonzero(qpanel == 'P')
        else:
            pos = ok_pos & (st.fold_identity.values != k)
            rows = np.flatnonzero((qpanel != 'P') & (qfold == k))
        w, b = _logreg(fp_pos[pos], fp_neg, nbits=nbits, seed=0 if k == 'P' else k + 1)
        out[rows] = score(w, b, rows)
        print(f'  PU model {k}: pos {pos.sum()} scored {len(rows)} ({time.time() - t:.0f}s)', flush=True)
    return pd.Series(out, index=c_sig.index, name='w2_pu')


# ------------------------------------------------------------------------------------------- E24 typicality
def _env_worker(smiles):
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog('rdApp.*')
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2)
    out = []
    for s in smiles:
        m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        if m is None:
            out.append(np.zeros(0, np.int64))
            continue
        fp = gen.GetSparseCountFingerprint(m)
        out.append(np.fromiter(fp.GetNonzeroElements().keys(), dtype=np.int64))
    return out


def _envs(smiles, workers):
    from multiprocessing import Pool
    chunks = np.array_split(np.asarray(smiles, dtype=object), max(1, workers * 8))
    with Pool(workers) as pool:
        parts = pool.map(_env_worker, [list(ch) for ch in chunks])
    return [x for p in parts for x in p]


def env_typicality(c_sig: pd.DataFrame, workers: int = 6) -> pd.DataFrame:
    t = time.time()
    pm = pd.read_parquet(AUX / 'pool_meta.parquet', columns=['key', 'smiles'])
    ref = _envs(pm.smiles.values, workers)
    allids = np.concatenate(ref)
    ids, cnt = np.unique(allids, return_counts=True)
    print(f'  pool environments: {len(ids)} distinct from {len(ref)} structures ({time.time() - t:.0f}s)', flush=True)
    pool_keys = set(pm.key.values)
    uniq = pd.unique(c_sig.smiles.values)
    cenv = _envs(uniq, workers)
    keys_of = c_sig.drop_duplicates('smiles').set_index('smiles').key.reindex(uniq).values
    res = np.full((len(uniq), 3), np.nan)
    for i, (e, k) in enumerate(zip(cenv, keys_of)):
        if len(e) == 0:
            continue
        pos = np.searchsorted(ids, e)
        pos = np.clip(pos, 0, len(ids) - 1)
        n = np.where(ids[pos] == e, cnt[pos], 0).astype(np.float64)
        if k in pool_keys:
            n = np.maximum(n - 1, 0)
        ln = np.log1p(n)
        res[i] = [ln.min(), ln.mean(), -(n <= 2).sum()]
    R = pd.DataFrame(res, index=uniq, columns=['w2_env_min', 'w2_env_mean', 'w2_env_rare']).reindex(c_sig.smiles.values)
    R.index = c_sig.index
    print(f'  environment typicality done ({time.time() - t:.0f}s)', flush=True)
    return R


def compute(q: pd.DataFrame, c_sig: pd.DataFrame, spectra: pd.DataFrame, workers: int = 6) -> pd.DataFrame:
    sys.path.insert(0, str(HERE))
    out = adduct_signals(c_sig, spectra)
    out = out.join(analog_signals(q, c_sig, workers=workers))
    out = out.join(env_typicality(c_sig, workers=workers))
    out['w2_pu'] = pu_prior(q, c_sig, workers=workers)
    return out
