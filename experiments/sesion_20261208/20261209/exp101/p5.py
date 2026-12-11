"""EXP101 P-5: FRNet-4 mean logit (public + 3 seeds trained without the 357 and the 250), z-scored within the list, as
a second rank column on ranks 2-25 next to the popularity prior (w_prior = 0.3), on the P-1 lists (STRAT off) and the
0.531 lists. Weight chosen on the 294, validated on the 250 NP and the 63 holdout. Control: FRNet logits computed with
the donor spectrum (another query of the same set, nearest precursor, shifted).
Step 1 caches logits to exp101/p5_logits.pkl (resumable); step 2 evaluates."""
import json, pickle, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / 'exp100'))
import f3  # noqa: E402  (loads the 4 FRNet models and the notebook scoring functions)
import p1  # noqa: E402
import h3b  # noqa: E402
BLIND = {'rypar': 'exp03/panel/blind', 'ciead': 'exp03/panel/ciead/blind', 'myco': 'exp07/myco_panel/blind',
         'np250': 'exp92/np_input/blind', 'mfsa': 'exp83/replay/upload', 'mycoext': 'exp83/replay/upload'}
WF = [0.1, 0.2, 0.3, 0.5]
CACHE = HERE / 'p5_logits.pkl'


def lists_of(name):
    ld, d, g = p1.SETS[name]
    lab = {r['molecule_id']: r['truth_metric_key'] for r in json.loads((ROOT / ld / 'labels.json').read_bytes())}
    fin = p1.rd(d, 'replay_ranked.csv') or p1.rd(d, 'submission_base0531.csv')
    pre = p1.rd(d, 'submission_pre_strat.csv')
    bef = p1.rd(d, 'replay_before_rank1.csv') or p1.rd(d, 'submission_pre_c2probe.csv')
    out = {}
    for m in lab:
        if m not in fin:
            continue
        F = fin[m].split(';')[:25]
        if bef is None:  # p63: no pre-C2 snapshot, P-1 not reconstructible -> 'off' = 'on'
            out[m] = (lab[m], F, F)
            continue
        P = pre[m].split(';'); B = bef[m].split(';')
        N = list(P)
        if F[0] != B[0]:
            N = [F[0]] + [x for x in N if x != F[0]]
        out[m] = (lab[m], F, N[:25])
    return g, out


def main():
    cache = pickle.loads(CACHE.read_bytes()) if CACHE.exists() else {}
    data = {}
    t0 = time.time()
    for name in BLIND:
        g, L = lists_of(name)
        panel = pd.read_parquet(ROOT / BLIND[name] / 'casmi_blind_panel.parquet')
        panel = panel[panel.molecule_id.isin(L)]
        pts = f3.SC['_f3_spectra'](panel)
        pm = panel.groupby('molecule_id').precursor_mz.first().astype(float)
        for i, (m, (t, F, N)) in enumerate(L.items()):
            data[m] = (g, t, F, N)
            if m in cache:
                continue
            dn = min((x for x in pm.index if x != m), key=lambda x: abs(pm[x] - pm[m]))
            cands = list(dict.fromkeys(F + N))
            rec = {}
            for arm, v in (('actual', pts.get(m, [])), ('donor', f3.shift(pts.get(dn, []), pm[m] - pm[dn]))):
                lg = f3.fr_logits(cands, v) if v else np.full(len(cands), np.nan)
                rec[arm] = dict(zip(cands, lg))
            cache[m] = rec
            if len(cache) % 20 == 0:
                CACHE.write_bytes(pickle.dumps(cache))
                print(name, i, len(cache), round(time.time() - t0), flush=True)
    CACHE.write_bytes(pickle.dumps(cache))
    pop = pd.read_csv('C:/casmi_data/datasets/dmitriigluzdov/casmi26-pubchem-popularity-prior/pool_popularity.csv',
                      usecols=['inchikey14', 'pop']).groupby('inchikey14')['pop'].max().to_dict()
    rows = []
    for m, (g, t, F, N) in data.items():
        rec = dict(group=g, mid=m)
        for base, S in (('on', F), ('off', N)):
            K = [p1.mk(s) for s in S]
            rr = lambda kk: 1 / (kk.index(t) + 1) if t in kk else 0.0  # noqa: E731
            rec[base] = rr(K)
            zp = h3b.rerank(K, [pop.get(k, np.nan) for k in K], 0.3)
            rec[base + '_p'] = rr(zp)
            pz = np.array([pop.get(k, np.nan) for k in K], dtype=float)
            for arm in ('actual', 'donor'):
                fl = np.array([cache[m][arm].get(s, np.nan) for s in S], dtype=float)
                for wf in WF:
                    sc = combo(pz, fl, 0.3, wf)
                    rec[f'{base}_p_fr{wf}_{arm}'] = rr(order(K, sc))
                    rec[f'{base}_fr{wf}_{arm}'] = rr(order(K, combo(pz, fl, 0.0, wf)))
        rows.append(rec)
    X = pd.DataFrame(rows)
    X.to_csv(HERE / 'p5_rows.csv', index=False)
    rng = np.random.default_rng(9001)
    res = {}
    for g, x in X.groupby('group'):
        r = {'n': len(x)}
        for b in ('on', 'off', 'on_p', 'off_p'):
            r[b] = round(x[b].mean(), 4)
        for c in [c for c in X.columns if '_fr' in c]:
            ref = c.split('_fr')[0]
            dd = (x[c] - x[ref]).to_numpy()
            bs = [dd[rng.integers(0, len(dd), len(dd))].mean() for _ in range(2000)]
            r[c] = dict(vs=ref, d=round(dd.mean(), 4), ci=[round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)])
        res[g] = r
    (HERE / 'p5.json').write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def z(v):
    v = np.array(v, dtype=float)
    ok = np.isfinite(v)
    if ok.sum() < 2:
        return np.zeros(len(v))
    v[~ok] = v[ok].min()
    sd = v.std()
    return (v - v.mean()) / sd if sd > 1e-9 else np.zeros(len(v))


def combo(pz, fl, wp, wf):
    return -np.log1p(np.arange(len(pz))) + wp * z(pz) + wf * z(fl)


def order(K, sc):
    o = [0] + list(1 + np.argsort(-sc[1:], kind='stable'))
    return [K[i] for i in o]


if __name__ == '__main__':
    main()
