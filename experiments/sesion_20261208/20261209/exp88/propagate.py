"""EXP88: transductive score propagation between spectrally similar queries of the same panel, on Exp64.

For each query q with Exp64 list L_q (25 candidates) the base score is s0(c) = 1/rank. Neighbours j of q
are other queries of the same panel whose best spectral cosine with q (same adduct, sqrt intensities,
greedy 0.01 Da matching) is >= TH; w = cosine. The neighbour's 'top' is its Exp64 head (TOPN=1) or its
top-3 weighted by 1/rank. Final score:
    s(c) = s0(c) + LAM * sum_j w_j^4 * sim(c, top_j) / sum_j w_j^4,   sim = Morgan-2 Tanimoto.
Ties keep the Exp64 order. Control: neighbours replaced by random queries of the same panel with the same
weights. Hyper-parameters are chosen on CIeaD only, then confirmed on Rypar, Myco, MFSA, Myco-ext.
Labels only for evaluation.
"""
import json, random, sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator

RDLogger.DisableLog('rdApp.*')
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / 'exp09/runtime'))
from metric_key import metric_key  # noqa: E402
sys.path.insert(0, str(ROOT / 'exp85'))
import transport_finales as T  # noqa: E402

canonical = lru_cache(maxsize=None)(metric_key)
GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
P294 = {'rypar': ('exp03/panel', 'exp03/base531/results'), 'ciead': ('exp03/panel/ciead', 'exp03/base531/ciead/results'),
        'myco': ('exp07/myco_panel', 'exp07/base531/results')}


@lru_cache(maxsize=None)
def fp(smiles):
    m = Chem.MolFromSmiles(smiles)
    return GEN.GetFingerprint(m) if m is not None else None


def cosine(a, b, tol=0.01):
    (ma, ia), (mb, ib) = a, b
    ia, ib = np.sqrt(ia), np.sqrt(ib)
    na, nb = np.linalg.norm(ia), np.linalg.norm(ib)
    if na == 0 or nb == 0:
        return 0.0
    pairs = []
    for i, m in enumerate(ma):
        j0, j1 = np.searchsorted(mb, m - tol), np.searchsorted(mb, m + tol, side='right')
        for j in range(j0, j1):
            pairs.append((ia[i] * ib[j], i, j))
    pairs.sort(reverse=True)
    ua, ub, tot = set(), set(), 0.0
    for v, i, j in pairs:
        if i in ua or j in ub:
            continue
        ua.add(i); ub.add(j); tot += v
    return tot / (na * nb)


def load():
    """Per panel: {mid: dict(list=[smiles]*25, truth=key, spectra=[(adduct, (mz, it))])}."""
    blind = json.loads((ROOT / 'exp64/blind.json').read_bytes())
    panels = {}
    for name, (src, rep) in P294.items():
        ev = pd.read_parquet(ROOT / rep / 'frozen_candidate_evidence.parquet', columns=['smiles', 'metric_key']).drop_duplicates()
        k2s = dict(zip(ev.metric_key, ev.smiles))
        base = pd.read_csv(ROOT / rep / 'replay_ranked.csv', dtype=str, keep_default_na=False).set_index('molecule_id').smiles
        for s in base:
            for x in s.split(';'):
                k2s.setdefault(canonical(x), x)
        lab = {r['molecule_id']: r for r in json.loads((ROOT / src / 'labels.json').read_bytes())}
        sp = pd.read_parquet(ROOT / src / 'blind/casmi_blind_panel.parquet')
        panels[name] = {mid: dict(list=[k2s.get(k) for k in item['actual']['frnet_ice_tail']], keys=item['actual']['frnet_ice_tail'],
                                  truth=lab[mid]['truth_metric_key'], spectra=[]) for mid, item in blind[name].items()}
        for r in sp.itertuples():
            mz = np.asarray(r.ms2_mzs, float); o = np.argsort(mz)
            panels[name][r.molecule_id]['spectra'].append((r.adduct, (mz[o], np.asarray(r.ms2_normalized_intensities, float)[o])))
    sub = pd.read_csv(ROOT / 'exp87/p63_out/submission_exp64.csv', dtype=str, keep_default_na=False).set_index('molecule_id').smiles
    sp = pd.read_parquet(ROOT / 'exp83/replay/upload/casmi_blind_panel.parquet')
    for name, src in (('mfsa', 'exp29'), ('mycoext', 'exp83/panel')):
        lab = {r['molecule_id']: r for r in json.loads((ROOT / src / 'labels.json').read_bytes())}
        panels[name] = {}
        for mid in lab:
            lst = sub[mid].split(';')[:25]
            panels[name][mid] = dict(list=lst, keys=[canonical(x) for x in lst], truth=lab[mid]['truth_metric_key'], spectra=[])
        for r in sp[sp.molecule_id.isin(set(lab))].itertuples():
            mz = np.asarray(r.ms2_mzs, float); o = np.argsort(mz)
            panels[name][r.molecule_id]['spectra'].append((r.adduct, (mz[o], np.asarray(r.ms2_normalized_intensities, float)[o])))
    return panels


def neighbour_matrix(P):
    mids = list(P)
    W = np.zeros((len(mids), len(mids)))
    for a in range(len(mids)):
        for b in range(a + 1, len(mids)):
            best = 0.0
            for ad1, x1 in P[mids[a]]['spectra']:
                for ad2, x2 in P[mids[b]]['spectra']:
                    if ad1 == ad2:
                        best = max(best, cosine(x1, x2))
            W[a, b] = W[b, a] = best
    return mids, W


def rank_of(keys, truth):
    return keys.index(truth) + 1 if truth in keys[:25] else 0


BASES = {'rr': lambda i: 1.0 / (i + 1), 'lin': lambda i: 1.0 - i / 25.0, 'exp3': lambda i: float(np.exp(-i / 3.0))}


def propagate(P, mids, W, lam, th, topn, base='rr', rng=None):
    out = {}
    tops = {}
    for m in mids:
        lst = P[m]['list']
        tops[m] = [(fp(s), 1.0 / (i + 1)) for i, s in enumerate(lst[:topn]) if s and fp(s) is not None]
    for a, m in enumerate(mids):
        nb = [(b, W[a, b]) for b in range(len(mids)) if b != a and W[a, b] >= th]
        if not nb:
            out[m] = rank_of(P[m]['keys'], P[m]['truth']); continue
        if rng is not None:
            pool = [b for b in range(len(mids)) if b != a]
            nb = [(rng.choice(pool), w) for _, w in nb]
        ws = np.array([w ** 4 for _, w in nb]); ws = ws / ws.sum()
        lst, keys = P[m]['list'], P[m]['keys']
        scores = []
        for i, s in enumerate(lst):
            f = fp(s) if s else None
            bonus = 0.0
            if f is not None:
                for (b, _), wj in zip(nb, ws):
                    t = tops[mids[b]]
                    if t:
                        sims = [DataStructs.TanimotoSimilarity(f, g) * v for g, v in t]
                        bonus += wj * sum(sims) / sum(v for _, v in t)
            scores.append(BASES[base](i) + lam * bonus)
        order = sorted(range(len(lst)), key=lambda i: (-scores[i], i))
        out[m] = rank_of([keys[i] for i in order], P[m]['truth'])
    return out


def rr(r):
    return 1.0 / r if r > 0 else 0.0


def main():
    panels = load()
    mats = {}
    for name, P in panels.items():
        cache = HERE / f'W_{name}.npz'
        if cache.exists():
            z = np.load(cache, allow_pickle=True); mats[name] = (list(z['mids']), z['W'])
        else:
            mats[name] = neighbour_matrix(P); np.savez(cache, mids=np.array(mats[name][0]), W=mats[name][1])
        print(name, 'missing smiles', sum(s is None for m in P for s in P[m]['list']), flush=True)
        print(name, len(P), 'queries with >=1 neighbour at 0.6:', int((mats[name][1] >= 0.6).any(1).sum()), flush=True)
    grid = [(lam, th, topn, b) for lam in (0.05, 0.1, 0.2, 0.35, 0.5) for th in (0.6, 0.7, 0.8) for topn in (1, 3) for b in ('rr', 'lin', 'exp3')]
    rows = []
    for name, P in panels.items():
        mids, W = mats[name]
        base = {m: rank_of(P[m]['keys'], P[m]['truth']) for m in mids}
        for g in grid:
            real = propagate(P, mids, W, *g)
            ctrl = propagate(P, mids, W, *g, rng=random.Random(8801))
            nonesmi = sum(s is None for m in mids for s in P[m]['list'])
            for m in mids:
                rows.append(dict(panel=name, mid=m, lam=g[0], th=g[1], topn=g[2], base=g[3], exp64_rank=base[m], prop_rank=real[m], ctrl_rank=ctrl[m]))
    D = pd.DataFrame(rows)
    D.to_csv(HERE / 'propagate_grid.csv', index=False)
    D['d'] = D.prop_rank.map(rr) - D.exp64_rank.map(rr)
    D['dc'] = D.ctrl_rank.map(rr) - D.exp64_rank.map(rr)
    tab = D.groupby(['panel', 'base', 'lam', 'th', 'topn'])[['d', 'dc']].mean().unstack('panel')
    print(tab.round(4).to_string())
    ci = D[D.panel == 'ciead'].groupby(['base', 'lam', 'th', 'topn']).d.mean()
    best = ci.idxmax()
    print('chosen on CIeaD', best, round(ci.max(), 5), flush=True)
    (HERE / 'chosen.json').write_text(json.dumps(dict(base=best[0], lam=float(best[1]), th=float(best[2]), topn=int(best[3]), ciead_delta=float(ci.max()))))


if __name__ == '__main__':
    main()


