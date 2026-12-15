"""sigbench_20261202 wave 1c: transductive co-test signals on the NP panel (P).

Scenarios: SX (all 250 panel identities hidden from every library, data/px/bench; the faithful co-test case)
and S2 (only the query identity hidden; siblings remain labelled references). The base model is trained on the
F panels of the main bench (S2) and applied to P. Views: TOP (full candidate list, base top-30) and ISO
(answer-formula isomers, library features removed). Lambda for z(base) + lam * z(signal) is chosen by nested
5-fold CV over P queries (the F panels are not co-test sets of the same kind).
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding='utf-8')
HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
os.environ.setdefault('V3CODE', str(HERE / 'data' / 'code'))
import bench as B  # noqa: E402
from run_wave1 import LIB_FEATS  # noqa: E402

RUN_DIR = Path(os.environ.get('CASMI_RUN_DIR', HERE / 'results'))
RUN_DIR.mkdir(parents=True, exist_ok=True)
OUT = HERE / 'results' / 'trans'
OUT.mkdir(parents=True, exist_ok=True)
AUX = HERE / 'data' / 'aux'
SIGCACHE = HERE / 'data' / 'signals'
SIGCACHE.mkdir(parents=True, exist_ok=True)
LAMS = (0.0, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0)


def fit_F_predict(cF, qF, feats, cT, seeds=(0, 1), rounds=400):
    X = cF[feats].values.astype(np.float32); y = cF.is_truth.values.astype(np.int32); g = cF.qid.values
    XT = cT[feats].values.astype(np.float32)
    return np.mean([B.fit_rank(X, y, g, seed=s, rounds=rounds).predict(XT) for s in seeds], 0)


def nested_blend(qP, c, base, sig, seed=0):
    """lambda (sign included) chosen on 4/5 of P queries, applied to the held-out 1/5; returns rr series."""
    s = np.asarray(sig, float).copy(); s[~np.isfinite(s)] = np.nanmedian(s) if np.isfinite(s).any() else 0
    zb = B.zscore_within(c.qid.values, base); zs = B.zscore_within(c.qid.values, s)
    lams = sorted(set(LAMS) | {-x for x in LAMS})
    rr = {l: B.rr_per_query(c.qid.values, zb + l * zs, c.is_truth.values, all_qids=qP.qid.values) for l in lams}
    rng = np.random.default_rng(seed)
    qids = qP.qid.values.copy(); rng.shuffle(qids)
    folds = np.array_split(qids, 5)
    out = pd.Series(0.0, index=qP.qid.values); chosen = []
    for k in range(5):
        te = folds[k]; tr = np.concatenate([folds[j] for j in range(5) if j != k])
        best = max(lams, key=lambda l: rr[l].reindex(tr).mean())
        chosen.append(best)
        out.loc[te] = rr[best].reindex(te).values
    return out, chosen, {l: float(v.mean()) for l, v in rr.items()}


def scaffolds_of(smiles):
    from rdkit import Chem, RDLogger
    from rdkit.Chem.Scaffolds import MurckoScaffold
    RDLogger.DisableLog('rdApp.*')
    out = []
    for s in smiles:
        try:
            m = Chem.MolFromSmiles(s)
            sc = MurckoScaffold.MakeScaffoldGeneric(MurckoScaffold.GetScaffoldForMol(m)) if m is not None else None
            out.append(Chem.MolToSmiles(sc) if sc is not None and sc.GetNumAtoms() > 0 else '')
        except Exception:  # noqa: BLE001
            out.append('')
    return np.array(out, dtype=object)


def main():
    import signals_fp as sp
    import signals_trans as st
    t0 = time.time()
    q, c, feats = B.load()
    feats_nolib = [f for f in feats if f not in LIB_FEATS]
    isF = q.set_index('qid').panel.reindex(c.qid.values).values != 'P'
    cF = c.loc[isF].reset_index(drop=True)
    scen_sets = [('S2', q, c, HERE / 'data' / 'bench')]
    px = HERE / 'data' / 'px' / 'bench'
    if (px / 'cands.parquet').exists():
        qx = pd.read_parquet(px / 'queries.parquet')
        cx = pd.read_parquet(px / 'cands.parquet').sort_values(['qid', 'pid'], kind='mergesort').reset_index(drop=True)
        scen_sets.append(('SX', qx, cx, px))
    nb = len(np.load(AUX / 'fp_bits.npy'))
    rows = []
    for scen, qq, cc, bdir in scen_sets:
        qP = qq[(qq.panel == 'P') & (qq.scenario == scen)].copy()
        cP = cc[cc.qid.isin(set(qP.qid))].reset_index(drop=True)
        spectra = pd.read_parquet(bdir / 'spectra.parquet')
        spectra = spectra[spectra.qid.isin(set(qP.qid))]
        tf = cP[cP.is_truth].groupby('qid').formula.first()
        for view in ['TOP', 'ISO']:
            if view == 'TOP':
                base = fit_F_predict(cF, None, feats, cP)
                r = pd.Series(base).groupby(cP.qid.values).rank(ascending=False, method='first').values
                m = r <= 30
            else:
                cFi = cF[cF.formula.values == cF.groupby('qid').apply(
                    lambda d: d.formula[d.is_truth].iloc[0] if d.is_truth.any() else '').reindex(cF.qid).values]
                cFi = cFi[q.set_index('qid').scenario.reindex(cFi.qid).values == 'S2'].reset_index(drop=True)
                m = cP.formula.values == tf.reindex(cP.qid).values
                base = np.full(len(cP), np.nan)
                base[m] = fit_F_predict(cFi, None, feats_nolib, cP.loc[m])
            cv = cP.loc[m].reset_index(drop=True); bv = base[m]
            qv = qP[qP.qid.isin(set(cv.qid))]
            uniq = pd.unique(cv.smiles.values)
            fpk, ok = sp.fingerprints(uniq, str(AUX / 'fp_bits.npy'), str(SIGCACHE), workers=6)
            sidx = {s: i for i, s in enumerate(uniq)}
            Fm = np.unpackbits(fpk, axis=1)[:, :nb].astype(np.float32)[[sidx[s] for s in cv.smiles.values]]
            scf = scaffolds_of(cv.smiles.values)
            t1 = time.time()
            S, info = st.compute(qv, cv, spectra, bv, Fm, scaffolds=scf)
            print(f'[{scen} {view}] graph {info} ({time.time() - t1:.0f}s)', flush=True)
            rr0 = B.rr_per_query(cv.qid.values, bv, cv.is_truth.values, all_qids=qv.qid.values)
            for name in S.columns:
                rr1, chosen, by = nested_blend(qv, cv, bv, S[name].values)
                d = B.paired_delta(qv.assign(panel='P', scenario=scen), rr0, rr1).iloc[0]
                sfa = B.same_formula_auc(cv, S[name].values)
                stand = B.rr_per_query(cv.qid.values, S[name].values, cv.is_truth.values, all_qids=qv.qid.values).mean()
                row = dict(scenario=scen, view=view, name=name, n=int(d['n']), base=float(d['mrr_a']), new=float(d['mrr_b']),
                           delta=float(d['delta']), lo=float(d['lo']), hi=float(d['hi']), rescues=int(d['rescues']),
                           losses=int(d['losses']), lams=chosen, sf_auc=sfa['auc'], standalone=float(stand),
                           best_lam_all=max(by, key=by.get), best_all=max(by.values()), **{f'g_{k}': v for k, v in info.items()})
                rows.append(row)
                print(f"[{scen} {view}] {name}: base {row['base']:.4f} -> {row['new']:.4f} ({row['delta']:+.4f} "
                      f"[{row['lo']:+.4f},{row['hi']:+.4f}]) r/l {row['rescues']}/{row['losses']} lams {chosen} "
                      f"sfAUC {row['sf_auc']:.3f} alone {row['standalone']:.4f}", flush=True)
    T = pd.DataFrame(rows)
    T.to_csv(OUT / 'summary.csv', index=False)
    json.dump({'rows': rows, 'seconds': time.time() - t0}, open(RUN_DIR / 'metrics.json', 'w'), indent=1, default=float)


if __name__ == '__main__':
    main()
