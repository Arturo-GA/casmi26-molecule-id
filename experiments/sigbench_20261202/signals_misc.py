"""Wave-2 CPU signals for sigbench_20261202.

  C10 unseen-label scaling (Eedi 2024)      -> mx_seen: candidate structure was in the FPNet training folds.
        Real test: the public FPNet saw every train structure, class-2 answers are unseen. Bench: the fold-k
        model saw train structures of the other folds; the P models saw every train structure except the panel.
        Hypothesis: the FPNet over-scores seen structures, so a negative weight on mx_seen helps (ISO view).
  B24 free-spectrum validation / jackknife   -> mx_vote, mx_min, mx_med: per-spectrum fragment explanation
        (public MetFrag-lite re-scorer, one spectrum at a time); vote = share of the molecule's spectra in which
        the candidate is the best explained among the scored set; min / median over spectra.
  B12/C11 stability under perturbation       -> mx_stab: mean explained share after dropping 30 % of peaks
        (5 seeded perturbations), minus the unperturbed score (robust candidates lose less).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
AUX = HERE / 'data' / 'aux'


def seen_flag(q: pd.DataFrame, c: pd.DataFrame) -> np.ndarray:
    ts = pd.read_parquet(AUX / 'train_structs.parquet', columns=['sid', 'inchikey14'])
    st = pd.read_parquet(AUX / 'structures.parquet', columns=['inchikey14', 'identity_group', 'fold_identity'])
    st = st.drop_duplicates('inchikey14').set_index('inchikey14')
    ik = ts.set_index('sid').inchikey14
    sid = c.train_sid.values
    cand_ik = np.where(sid >= 0, ik.reindex(np.maximum(sid, 0)).values, None)
    cfold = st.fold_identity.reindex(cand_ik).values
    cgrp = st.identity_group.reindex(cand_ik).values
    qi = q.set_index('qid')
    qpanel = qi.panel.reindex(c.qid.values).values
    qfold = qi.grp_fold.reindex(c.qid.values).values
    qgrp = qi.grp.reindex(c.qid.values).values
    panel_groups = set(q[q.panel == 'P'].grp.astype(int))
    is_train = sid >= 0
    seen_F = is_train & (cfold != qfold) & (qpanel != 'P')
    in_panel = np.array([(g in panel_groups) if g == g else False for g in cgrp])
    seen_P = is_train & ~in_panel & (qpanel == 'P')
    seen = seen_F | seen_P
    seen &= ~(cgrp == qgrp)          # the query identity itself is never seen
    return seen.astype(np.float64)


def _worker(args):
    cpart, spart, seed = args
    sys.path.insert(0, str(AUX))
    import frag_rescore as fr
    fr.warmup()
    cache = {}
    rng = np.random.default_rng(seed)
    out = pd.DataFrame(index=cpart.index, columns=['mx_vote', 'mx_min', 'mx_med', 'mx_stab'], dtype='float64')
    by_q = {k: v for k, v in spart.groupby('qid')}
    for qid, g in cpart.groupby('qid', sort=False):
        sp = by_q.get(qid)
        if sp is None:
            continue
        spec = [dict(mz=np.asarray(m, float), it=np.asarray(i, float) / max(np.max(i), 1e-12), adduct=a, prec=p, mode=md)
                for m, i, a, p, md in zip(sp.mz, sp.it, sp.adduct, sp.prec, sp['mode']) if len(m) >= 3]
        if not spec:
            continue
        smi = list(g.smiles.values)
        per = np.array([[np.nan if v is None else v for v in fr.score_molecule([s], smi, cache=cache)] for s in spec])
        full = np.array([np.nan if v is None else v for v in fr.score_molecule(spec, smi, cache=cache)])
        best = np.nanmax(per, axis=1, keepdims=True)
        vote = np.nanmean(per >= best - 1e-9, axis=0)
        pert = []
        for _ in range(5):
            sp2 = []
            for s in spec:
                keep = rng.random(len(s['mz'])) > 0.3
                if keep.sum() < 2:
                    keep[:] = True
                sp2.append(dict(s, mz=s['mz'][keep], it=s['it'][keep]))
            pert.append([np.nan if v is None else v for v in fr.score_molecule(sp2, smi, cache=cache)])
        pert = np.array(pert)
        out.loc[g.index, 'mx_vote'] = vote
        out.loc[g.index, 'mx_min'] = np.nanmin(per, axis=0)
        out.loc[g.index, 'mx_med'] = np.nanmedian(per, axis=0)
        out.loc[g.index, 'mx_stab'] = np.nanmean(pert, axis=0) - full
        if len(cache) > 30000:
            cache.clear()
    return out


def frag_consistency(c_sig: pd.DataFrame, spectra: pd.DataFrame, workers: int = 6) -> pd.DataFrame:
    from multiprocessing import Pool
    qids = c_sig.qid.unique()
    jobs = []
    for i, ch in enumerate(np.array_split(qids, workers * 6)):
        m = c_sig.qid.isin(ch)
        jobs.append((c_sig.loc[m, ['qid', 'smiles']], spectra[spectra.qid.isin(ch)], i))
    with Pool(workers) as pool:
        parts = pool.map(_worker, jobs)
    return pd.concat(parts).reindex(c_sig.index)
