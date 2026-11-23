"""FRIGID-BENCH / MIST: score the MIST fingerprints against the truth (kept on this PC) and combine them with the
candidate consensus (addendum B of the protocol).

    .venv\\Scripts\\python.exe -X utf8 experiments\\frigid_bench_20261123\\score_mist.py [--ppm 20] [--write-inputs]
Reads results/mist/mist_{msg,canopus}_aug_ppm<ppm>.npz (probabilities per molecule and formula tag, no identities).
B1: Tanimoto of the binarised MIST fingerprint with the true one, per checkpoint, reading and group.
B2: per-bit logistic regression (count among the first 3 candidates, logit of both MIST probabilities), 2-fold cross-
    validation by molecule, on bits = top K with K = rounded sum of probabilities; paired with the consensus rule.
--write-inputs: payload/gen_in_mist.parquet for the generator (variants mist_msg, mist_can, mist_avg, comb).
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem

RDLogger.DisableLog('rdApp.*')
HERE = Path(__file__).resolve().parent
THR = 0.187


def tani(a, b):
    a, b = a.astype(bool), b.astype(bool)
    return (a & b).sum(-1) / np.maximum((a | b).sum(-1), 1)


def topk(p, k):
    out = np.zeros_like(p, bool)
    for i in range(len(p)):
        if k[i] > 0:
            out[i, np.argsort(-p[i])[:int(k[i])]] = True
    return out


def boot(d, n=4000, seed=0):
    d = np.asarray(d, float)
    rng = np.random.default_rng(seed)
    m = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    return [float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))]


def fp_of(smiles):
    m = Chem.MolFromSmiles(smiles)
    v = np.zeros(4096, bool)
    if m is not None:
        v[list(AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=4096).GetOnBits())] = True
    return v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ppm', default='20')
    ap.add_argument('--write-inputs', action='store_true')
    a = ap.parse_args()
    truth = pd.read_parquet(HERE / 'private' / 'frigid_truth.parquet').set_index('molecule_id')
    fin = pd.read_parquet(HERE / 'payload' / 'frigid_in.parquet').set_index('molecule_id')
    Z = {c: np.load(HERE / 'results' / 'mist' / f'mist_{c}_aug_ppm{a.ppm}.npz') for c in ('msg', 'canopus')}
    ids, tags = Z['msg']['molecule_id'], Z['msg']['tag']
    assert (ids == Z['canopus']['molecule_id']).all() and (tags == Z['canopus']['tag']).all()
    T = np.zeros((len(ids), 4096), bool)
    for i, m in enumerate(ids):
        T[i, list(truth.loc[m, 'true_bits'])] = True
    grp = np.array([truth.loc[m, 'group'] for m in ids])
    out = {}

    print('== B1: MIST fingerprint vs the true fingerprint (formula tag "true")')
    readings = {}
    for c in ('msg', 'canopus'):
        for rd in ('spec', 'merged'):
            readings[f'{c}|{rd}'] = (Z[c][f'p_{rd}'].astype(np.float32), Z[c]['ok'])
    readings['avg|spec'] = ((readings['msg|spec'][0] + readings['canopus|spec'][0]) / 2, Z['msg']['ok'] & Z['canopus']['ok'])
    readings['avg|msg-spec+can-merged'] = ((readings['msg|spec'][0] + readings['canopus|merged'][0]) / 2, Z['msg']['ok'] & Z['canopus']['ok'])
    for name, (P, ok) in readings.items():
        for g in ('np', 'e180'):
            m = ok & (tags == 'true') & (grp == g)
            p, t = P[m], T[m]
            t187 = tani(p >= THR, t)
            ksum = topk(p, np.rint(p.sum(1)))
            tk = tani(ksum, t)
            cos = (p * t).sum(1) / np.maximum(np.linalg.norm(p, axis=1) * np.sqrt(t.sum(1)), 1e-9)
            best = max((float(tani(p >= th, t).mean()), th) for th in (0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5))
            res = dict(n=int(m.sum()), tanimoto_thr0187=float(t187.mean()), tanimoto_topk_sum=float(tk.mean()), cosine=float(cos.mean()),
                       share_ge_0_5=float((t187 >= 0.5).mean()), share_ge_0_7=float((t187 >= 0.7).mean()), bits_on=float((p >= THR).sum(1).mean()),
                       bits_true=float(t.sum(1).mean()), best_threshold_posthoc=best)
            out[f'B1|{name}|{g}'] = res
            print(f"  {name:26s} {g:5s} n {res['n']:3d} | Tanimoto p>=0.187 {res['tanimoto_thr0187']:.3f} | top-K(sum p) {res['tanimoto_topk_sum']:.3f} | cosine {res['cosine']:.3f} "
                  f"| >=0.5 {res['share_ge_0_5']:.0%} >=0.7 {res['share_ge_0_7']:.0%} | bits on {res['bits_on']:.0f} vs true {res['bits_true']:.0f} | best threshold (post hoc) {best[1]} -> {best[0]:.3f}")
    hr = truth.loc[ids[tags == 'true']]
    for g in ('np', 'e180'):
        print(f"  our HR encoder (p>=0.5)    {g:5s} n {int((hr.group == g).sum()):3d} | Tanimoto {hr[hr.group == g].pred_true_tanimoto.mean():.3f}")

    print('\n== B2: candidate consensus + MIST on the natural products that have a pipeline list (answer removed)')
    cl = pd.read_parquet(HERE / 'private' / 'cand_lists.parquet').set_index('molecule_id')
    mids = list(cl.index)
    pos = {(m, t): i for i, (m, t) in enumerate(zip(ids, tags))}
    C = np.zeros((len(mids), 4096), np.int8)
    C5 = np.zeros((len(mids), 4096), np.int8)
    Tm = np.zeros((len(mids), 4096), bool)
    Pm = np.zeros((len(mids), 4096), np.float32)
    Pc = np.zeros((len(mids), 4096), np.float32)
    has = np.zeros(len(mids), bool)
    for i, m in enumerate(mids):
        fps = [fp_of(s) for s in cl.loc[m, 'cand_smiles']]
        C[i] = np.sum(fps[:3], axis=0)
        C5[i] = np.sum(fps[:5], axis=0)
        Tm[i, list(truth.loc[m, 'true_bits'])] = True
        j = pos.get((m, 'lead'))
        if j is not None and Z['msg']['ok'][j] and Z['canopus']['ok'][j]:
            has[i] = True
            Pm[i] = Z['msg']['p_spec'][j]
            Pc[i] = Z['canopus']['p_merged'][j]
    maj3 = C >= 2
    t_maj = tani(maj3, Tm)
    lg = lambda p: np.clip(np.log(np.clip(p, 1e-5, 1 - 1e-5) / (1 - np.clip(p, 1e-5, 1 - 1e-5))), -10, 10)
    fold = np.array([int(hashlib.blake2b(m.encode(), digest_size=4).hexdigest(), 16) % 2 for m in mids])
    from sklearn.linear_model import LogisticRegression
    variants = {}
    feats = {'comb': lambda idx: np.column_stack([C[idx].ravel(), lg(Pm[idx]).ravel(), lg(Pc[idx]).ravel()]),
             'cons_only_lr': lambda idx: C[idx].ravel()[:, None].astype(np.float32),
             'mist_only_lr': lambda idx: np.column_stack([lg(Pm[idx]).ravel(), lg(Pc[idx]).ravel()])}
    for name, fx in feats.items():
        prob = np.zeros((len(mids), 4096), np.float32)
        coefs = []
        for f in (0, 1):
            tr = np.flatnonzero(has & (fold != f))
            te = np.flatnonzero(has & (fold == f))
            lr = LogisticRegression(C=1.0, max_iter=400).fit(fx(tr), Tm[tr].ravel())
            prob[te] = lr.predict_proba(fx(te))[:, 1].reshape(len(te), 4096)
            coefs.append([float(x) for x in lr.coef_[0]] + [float(lr.intercept_[0])])
        on = topk(prob, np.rint(prob.sum(1)))
        on[~has] = maj3[~has]                                         # no MIST reading (negative mode only): the consensus stays
        variants[name] = (on, prob, coefs)
    variants['mist_msg_thr'] = (np.where(has[:, None], Pm >= THR, maj3), Pm, None)
    variants['mist_avg_thr'] = (np.where(has[:, None], (Pm + Pc) / 2 >= THR, maj3), (Pm + Pc) / 2, None)
    res_b2 = dict(n=len(mids), with_mist=int(has.sum()), maj3=float(t_maj.mean()), maj3_with_mist=float(t_maj[has].mean()))
    print(f"  molecules {len(mids)} | with a MIST reading {int(has.sum())} | consensus (>=2 of 3) Tanimoto {t_maj.mean():.3f} (>=0.7: {(t_maj >= 0.7).mean():.0%}; >=0.5: {(t_maj >= 0.5).mean():.0%})")
    for name, (on, prob, coefs) in variants.items():
        t = tani(on, Tm)
        d = t - t_maj
        ci = boot(d)
        res_b2[name] = dict(tanimoto=float(t.mean()), delta_vs_maj3=float(d.mean()), ci95=ci, share_ge_0_7=float((t >= 0.7).mean()), share_ge_0_5=float((t >= 0.5).mean()),
                            better=int((d > 1e-9).sum()), worse=int((d < -1e-9).sum()), coefs=coefs)
        print(f"  {name:14s} Tanimoto {t.mean():.3f} | vs consensus {d.mean():+.3f} [{ci[0]:+.3f},{ci[1]:+.3f}] | better {int((d > 1e-9).sum())} worse {int((d < -1e-9).sum())} "
              f"| >=0.7: {(t >= 0.7).mean():.0%} >=0.5: {(t >= 0.5).mean():.0%}" + (f" | coefficients {np.round(coefs[0], 2).tolist()}" if coefs else ''))
    lo = t_maj < 0.4
    if lo.any():
        print(f"  where the consensus is poor (<0.4, n {int(lo.sum())}): consensus {t_maj[lo].mean():.3f} | comb {tani(variants['comb'][0], Tm)[lo].mean():.3f} | mist only {tani(variants['mist_avg_thr'][0], Tm)[lo].mean():.3f}")
    out['B2'] = res_b2
    (HERE / 'results').mkdir(exist_ok=True)
    (HERE / 'results' / f'score_mist_ppm{a.ppm}.json').write_text(json.dumps(out, indent=1), encoding='utf-8')

    if a.write_inputs:
        rows = []
        for i, m in enumerate(mids):
            if not has[i]:
                continue
            f = fin.loc[m, 'formula']
            for v in ('comb', 'mist_avg_thr', 'mist_msg_thr'):
                rows.append(dict(molecule_id=m, variant=v, formula=f, fp_bits=[int(b) for b in np.flatnonzero(variants[v][0][i])]))
        g = pd.DataFrame(rows).sort_values(['variant', 'molecule_id'], key=lambda s: s.map({'comb': 0, 'mist_avg_thr': 1, 'mist_msg_thr': 2}) if s.name == 'variant' else s)
        g.to_parquet(HERE / 'payload' / 'gen_in_mist.parquet', index=False)
        print('generator inputs', len(g), g.variant.value_counts().to_dict())


if __name__ == '__main__':
    main()
