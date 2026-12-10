"""EXP95 step b: where does Engine 1's own ranker put the truth inside the enlarged analog pool?
Only queries whose truth was generated (coverage_rows.csv). Pool = K60 neighbours (notebook features + analog_ranker3,
FPNet features absent -> NaN as when the notebook's fpnet logits are unavailable); SELF pool ranked by frag score.
A tail rescue needs the truth among the top 3 non-list candidates."""
import json, sys
from pathlib import Path
import pandas as pd
import lightgbm as lgb

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import e95_parents as E  # noqa: E402
ac = E.ac

E.init()
lib = E.LIB
model = lgb.Booster(model_file=str(E.SRC / 'analog_ranker3.txt'))
feats = model.feature_name()
cov = pd.read_csv(HERE / 'coverage_rows.csv')
pos = set(cov.mid[(cov.K60 == True) | (cov.SELF == True)])  # noqa: E712
tk = [t for t in E.tasks() if t[0] in pos]
out = []
for mid, q, base, truth in tk:
    listed = {ac.ik14(s) for s in base[:25]}
    rec = dict(mid=mid)
    ac.TOP_NEIGHBOURS = 60
    nb = ac.neighbours(lib, q)
    for k in (12, 30, 60):
        c = ac.generate_candidates(lib, nb[:k])
        if c.empty or truth not in set(c.ik14):
            rec[f'K{k}'] = None
            continue
        f = ac.features(c, q)
        f = ac.add_fp_features(f, None, None, None)
        f['pred'] = model.predict(f[feats])
        f = f[~f.ik14.isin(listed)].sort_values('pred', ascending=False).drop_duplicates('ik14').reset_index(drop=True)
        rec[f'K{k}'] = int(f.index[f.ik14 == truth][0]) + 1
        rec[f'K{k}_pool'] = len(f)
        fr = f.sort_values('frag', ascending=False).reset_index(drop=True)
        rec[f'K{k}_frag'] = int(fr.index[fr.ik14 == truth][0]) + 1
    from rdkit import Chem
    from rdkit.Chem.Descriptors import ExactMolWt
    mt = next(p - ac.ADDUCT_MASS[a] for a, p, _, _ in q if a in ac.ADDUCT_MASS)
    rows = []
    for rank, s in enumerate(base[:25]):
        m = Chem.MolFromSmiles(s)
        if m is None:
            continue
        for path in E.edit_paths(mt - ExactMolWt(m), 0.006):
            for g in E.generate(s, path):
                rows.append((ac.ik14(g), g, rank))
    S = pd.DataFrame(rows, columns=['ik14', 'smiles', 'rank']).dropna().drop_duplicates('ik14')
    S = S[~S.ik14.isin(listed)]
    if truth in set(S.ik14):
        import frag_rescore as fr_
        sc = fr_.score_molecule(ac.frag_spectra(q), list(S.smiles))
        S['frag'] = [float('-inf') if v is None else v for v in sc]
        S = S.sort_values('frag', ascending=False).reset_index(drop=True)
        rec['SELF_frag'] = int(S.index[S.ik14 == truth][0]) + 1
        rec['SELF_pool'] = len(S)
    print(rec, flush=True)
    out.append(rec)
(HERE / 'rank.json').write_text(json.dumps(out, indent=1))
