"""EXP91 step 2: A (GLACIER fine-tuned on enveda-180 timsTOF) as a negative-mode voter on the final lists.

Scores: exp91/scores/{A,Z}_{panel}.json  ({mid: {smiles: gl_ex_mean|null}}, negative spectra only).
Lists : exp91/score_in/lists_{panel}.json (np92/p63: Exp64 lists; p294: .531 lists, Exp64 lists are not stored).
Policies (label-free), applied to lists of queries that have negative spectra:
  fuse_w  : C1-NEG fusion without the jnliang scores we do not have: inside each same-formula group of positions 2-25,
            reorder by z(1/rank) + w z(score), z within the group (ddof 1; missing = 0); members go back to the same
            slots; rank 1 fixed (KEEP1).
  swap_t  : head swap: the same-formula candidate with the highest score replaces the leader if its z over the top-25
            (ddof 0) exceeds the leader's by > t; the leader goes to 2.
  scope   : 'neg_only' (no positive spectrum: what C1-NEG targets) or 'any_neg'.
Each policy with A, with Z (public GLACIER, control) and with shuffled A (scores permuted inside each list, control).
"""
import json, sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

RDLogger.DisableLog('rdApp.*')
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / 'exp09/runtime'))
from metric_key import metric_key  # noqa: E402
key = lru_cache(maxsize=None)(metric_key)


@lru_cache(maxsize=None)
def formula(s):
    m = Chem.MolFromSmiles(s)
    return CalcMolFormula(m) if m is not None else None


def rank_of(L, truth):
    seen = []
    for s in L[:25]:
        k = key(s)
        if k in seen:
            continue
        seen.append(k)
        if k == truth:
            return len(seen)
    return 0


def z(v, ddof):
    v = np.asarray(v, float); out = np.zeros_like(v); ok = np.isfinite(v)
    if ok.sum() > ddof:
        sd = v[ok].std(ddof=ddof)
        if sd > 1e-9:
            out[ok] = (v[ok] - v[ok].mean()) / sd
    return out


def fuse(L, sc, w):
    L = list(L[:25]); f = [formula(s) for s in L]
    out = list(L)
    for fm in set(x for x in f[1:] if x):
        idx = [i for i in range(1, len(L)) if f[i] == fm]
        if len(idx) < 2:
            continue
        r = z([1 / (i + 1) for i in idx], 1); s = z([sc.get(L[i], np.nan) if sc.get(L[i]) is not None else np.nan for i in idx], 1)
        o = np.argsort(-(r + w * s), kind='stable')
        for slot, j in zip(idx, o):
            out[slot] = L[idx[j]]
    return out


def swap(L, sc, t):
    L = list(L[:25]); f0 = formula(L[0])
    vals = np.array([sc.get(s) if sc.get(s) is not None else np.nan for s in L], float)
    if not np.isfinite(vals[0]):
        return L
    zz = z(vals, 0)
    cand = [i for i in range(1, len(L)) if formula(L[i]) == f0 and np.isfinite(vals[i]) and key(L[i]) != key(L[0])]
    if not cand:
        return L
    b = max(cand, key=lambda i: vals[i])
    if zz[b] - zz[0] > t:
        x = L.pop(b); L.insert(0, x)
    return L


POL = {**{f'fuse_{w}': (fuse, w) for w in (0.25, 0.5, 1.0)}, **{f'swap_{t}': (swap, t) for t in (0.5, 1.0, 1.5)}}


def run(panel):
    lists = json.loads((HERE / 'score_in' / f'lists_{panel}.json').read_bytes())
    S = {n: json.loads((HERE / 'scores' / f'{n}_{panel}.json').read_bytes()) for n in ('A', 'Z') if (HERE / 'scores' / f'{n}_{panel}.json').exists()}
    rng = np.random.default_rng(9101)
    rows = []
    for mid, m in lists.items():
        L = m.get('exp64') or m['base']
        rec = dict(panel=panel, mid=mid, neg_only=m['neg_only'], has_neg=m['has_neg'], ref=rank_of(L, m['truth']),
                   base=rank_of(m['base'], m['truth']))
        for sn, sd in S.items():
            sc = sd.get(mid)
            if sc is None:
                for pn in POL:
                    rec[f'{sn}:{pn}'] = rec['ref']
                    if sn == 'A':
                        rec[f'Ashuf:{pn}'] = rec['ref']
                continue
            vals = list(sc.values()); perm = rng.permutation(len(vals))
            shuf = dict(zip(sc.keys(), [vals[i] for i in perm]))
            # standalone: truth rank by score alone
            ok = [(s, v) for s, v in sc.items() if v is not None]
            order = [s for s, _ in sorted(ok, key=lambda kv: -kv[1])]
            rec[f'{sn}:alone'] = rank_of(order, m['truth']) if order else 0
            for pn, (fn, prm) in POL.items():
                rec[f'{sn}:{pn}'] = rank_of(fn(L, sc, prm), m['truth'])
                if sn == 'A':
                    rec[f'Ashuf:{pn}'] = rank_of(fn(L, shuf, prm), m['truth'])
        rows.append(rec)
    return pd.DataFrame(rows)


def rr(x):
    x = np.asarray(x, float)
    return np.where((x >= 1) & (x <= 25), 1 / np.where(x > 0, x, 1), 0.0)


def main():
    D = pd.concat([run(p) for p in ('p294', 'p63', 'np92') if (HERE / 'score_in' / f'lists_{p}.json').exists()], ignore_index=True)
    for c in [c for c in D.columns if ':' in c and not c.endswith(':alone')]:
        D[c] = D[c].fillna(D.ref)
    D.to_csv(HERE / 'c1neg_ranks.csv', index=False)
    res = {}
    for panel_set, pn in (('ext357', ['p294', 'p63']), ('np250', ['np92'])):
        for scope in ('neg_only', 'has_neg'):
            sub = D[D.panel.isin(pn) & D[scope]]
            r = dict(n=int(len(sub)), ref_mrr=round(float(rr(sub.ref).mean()), 4) if len(sub) else None)
            for c in [c for c in D.columns if ':' in c and not c.endswith(':alone')]:
                if c not in sub or sub[c].isna().all():
                    continue
                d = rr(sub[c]) - rr(sub.ref)
                r[c] = dict(delta=round(float(d.mean()), 4), first_gain=int(((sub[c] == 1) & (sub.ref != 1)).sum()),
                            first_loss=int(((sub[c] != 1) & (sub.ref == 1)).sum()))
            both = sub.dropna(subset=[k for k in ('A:alone', 'Z:alone') if k in sub])
            alone = {k: round(float(rr(both[k]).mean()), 4) for k in ('A:alone', 'Z:alone') if k in both}
            alone['n_scored'] = int(len(both)); alone['ref_on_scored'] = round(float(rr(both.ref).mean()), 4) if len(both) else None
            r['alone_mrr'] = alone
            res[f'{panel_set}/{scope}'] = r
    (HERE / 'c1neg.json').write_text(json.dumps(res, indent=1))
    for k, v in res.items():
        print(k, 'n', v['n'], 'ref', v['ref_mrr'], 'alone', v['alone_mrr'])
        for c, x in v.items():
            if isinstance(x, dict) and 'delta' in x and (x['delta'] != 0 or x['first_loss'] or x['first_gain']):
                print('   ', c, x)


if __name__ == '__main__':
    main()
