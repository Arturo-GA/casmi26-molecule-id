"""Protected isomer layer over a final top-25 list (isolayer_0520, 3-dic-2026).

Deployable form of the layer evaluated in experiments/sigbench_20261202 (Enmiendas 13, 16 and 17):
  * groups = candidates of the top 25 with the same molecular formula (RDKit CalcMolFormula, identical to the pool's
    formula strings), groups of >= 2 members;
  * the group's library leader (largest engine lib_max, ties -> better rank) keeps its slot when its lib_max is > 0
    and exceeds the second best by >= GAP; it is then left out of the group;
  * the other members are re-sorted inside the slots they already occupy by
        fused = z(1 / rank) + LAM * z(IR2L)
    z = (x - mean) / std (ddof 1) over the members, computed on finite values, non-finite or undefined -> 0
    (so a member without an IR2L score, or a group without any, keeps the rank part only); ties keep rank order;
  * members without an IR2L score (candidates outside the engine pool) keep their slot; only scored members are
    re-sorted among themselves (Enmienda 19; a no-op on the bench, where every group member has a score);
  * candidates outside these groups never move, the set of candidates never changes.
LAM = 2, GAP = 0.05 were chosen by maximin over the two bench bases on the F panels only (Enmienda 17).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

TOPN, LAM, GAP = 25, 2.0, 0.05


def formula_of(smiles):
    try:
        from rdkit import Chem
        from rdkit.Chem import rdMolDescriptors
        m = Chem.MolFromSmiles(str(smiles))
        return rdMolDescriptors.CalcMolFormula(m) if m is not None else None
    except Exception:
        return None


def zscore(x):
    """Bench zgroup on one group: finite-value mean / std (ddof 1); non-finite results -> 0."""
    x = np.asarray(x, np.float64)
    ok = np.isfinite(x)
    out = np.zeros(len(x))
    if ok.sum() < 2:
        return out
    mu = x[ok].mean()
    sd = x[ok].std(ddof=1)
    with np.errstate(divide='ignore', invalid='ignore'):
        z = (x - mu) / sd
    return np.where(np.isfinite(z), z, 0.0)


def layer_one(formulas, ir, libmax, lam=LAM, gap=GAP, topn=TOPN, scored_only=True):
    """New order (list of indices into the input list) and a small report for one molecule.

    scored_only (Enmienda 19): after the protected leader is set aside, only the members with a finite IR2L score are
    re-sorted, among the slots they hold; members without a score (candidates outside the engine pool) keep their slot.
    On the bench every member of the truth-formula group has a score, so this changes nothing there."""
    n = len(formulas)
    order = list(range(n))
    top = min(n, topn)
    groups = {}
    for i in range(top):
        f = formulas[i]
        if f:
            groups.setdefault(f, []).append(i)
    rep = dict(groups=0, protected=0, resorted=0, moved=0, with_ir=0, unscored_kept=0)
    for f, idx in groups.items():
        if len(idx) < 2:
            continue
        rep['groups'] += 1
        lm = np.nan_to_num(np.asarray([libmax[i] for i in idx], np.float64), nan=0.0)
        o = sorted(range(len(idx)), key=lambda k: (-lm[k], idx[k]))
        members = list(idx)
        if gap is not None and lm[o[0]] > 0 and lm[o[0]] - lm[o[1]] >= gap:
            members.remove(idx[o[0]])
            rep['protected'] += 1
        if scored_only:
            kept = [m for m in members if not np.isfinite(float(ir[m]))]
            rep['unscored_kept'] += len(kept)
            members = [m for m in members if np.isfinite(float(ir[m]))]
        if len(members) < 2:
            continue
        pos = np.asarray(members, np.float64) + 1.0
        irv = np.asarray([ir[i] for i in members], np.float64)
        rep['with_ir'] += int(np.isfinite(irv).sum())
        zb = zscore(1.0 / pos)
        zi = zscore(irv)
        fused = zb + lam * zi if np.isfinite(lam) else zi + 1e-9 * zb
        new = [members[k] for k in sorted(range(len(members)), key=lambda k: (-fused[k], members[k]))]
        slots = sorted(members)
        rep['resorted'] += 1
        for s, m in zip(slots, new):
            if order[s] != m:
                rep['moved'] += 1
            order[s] = m
    return order, rep


def load_models(model_dir):
    import lightgbm as lgb
    model_dir = Path(model_dir)
    spec = json.loads((model_dir / 'feature_spec.json').read_text(encoding='utf-8'))
    boosters = [lgb.Booster(model_file=str(model_dir / f'ir2l_seed{s}.txt')) for s in spec['seeds']]
    return boosters, spec


def ir2l_scores(df, boosters, spec):
    """Mean IR2L score over the seed models; df must hold every column of spec['feature_order']."""
    X = df[spec['feature_order']].to_numpy(np.float32)
    if len(X) == 0:
        return np.zeros(0)
    return np.mean([b.predict(X) for b in boosters], 0)
