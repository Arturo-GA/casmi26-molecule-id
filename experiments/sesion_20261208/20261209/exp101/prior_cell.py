# ===== Ours (EXP101 H-3b, 11 Dec): popularity prior as a rank column on ranks 2-25 (rank 1 never moves) =====
# s_i = -log(1+i) + 0.3 * z(pop) over the list's top 25 (pop = PubChem popularity of the candidate's InChIKey-14 from
# dmitriigluzdov/casmi26-pubchem-popularity-prior pool_popularity.csv; missing = list minimum). Measured on our replays:
# +0.016 MRR on 294 queries, +0.003 on 250 NP, +0.011 on a 63-query holdout; shuffled-prior control negative.
# Any error keeps submission.csv exactly as it was.
def _exp101_prior(work='/kaggle/working', w=0.3):
    import json, os, time
    from pathlib import Path
    import numpy as np
    import pandas as pd
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.*')
    t0 = time.time()
    src = sorted(Path('/kaggle/input').rglob('pool_popularity.csv'))
    assert src, 'pool_popularity.csv not mounted'
    pop = pd.read_csv(src[0], usecols=['inchikey14', 'pop']).groupby('inchikey14')['pop'].max().to_dict()
    sp = os.path.join(work, 'submission.csv')
    sub = pd.read_csv(sp, dtype=str, keep_default_na=False)
    col = 'smiles' if 'smiles' in sub.columns else sub.columns[1]
    cache = {}

    def ik(s):
        if s not in cache:
            try:
                m = Chem.MolFromSmiles(s)
                cache[s] = Chem.MolToInchiKey(m)[:14] if m is not None else None
            except Exception:
                cache[s] = None
        return cache[s]
    new, changed, r1, cover = [], 0, 0, []
    for x in sub[col]:
        L = [t for t in x.split(';') if t]
        top = L[:25]
        v = np.array([pop.get(ik(s), np.nan) if ik(s) else np.nan for s in top], dtype=float)
        ok = np.isfinite(v)
        cover.append(float(ok.mean()) if len(v) else 0.0)
        if len(top) >= 3 and ok.sum() >= 2:
            v[~ok] = v[ok].min()
            sd = v.std()
            z = (v - v.mean()) / sd if sd > 1e-9 else np.zeros(len(v))
            sc = -np.log1p(np.arange(len(top))) + w * z
            order = [0] + list(1 + np.argsort(-sc[1:], kind='stable'))
            top = [top[i] for i in order]
        y = ';'.join(top + L[25:])
        assert sorted(y.split(';')) == sorted(L) and y.split(';')[0] == L[0]
        new.append(y); changed += y != x; r1 += y.split(';')[0] != x.split(';')[0]
    assert r1 == 0
    res = sub.assign(**{col: new})
    assert len(res) == len(sub) and (res.molecule_id == sub.molecule_id).all()
    sub.to_csv(os.path.join(work, 'submission_pre_exp101prior.csv'), index=False)
    res.to_csv(sp + '.prior_tmp', index=False); os.replace(sp + '.prior_tmp', sp)
    audit = dict(w=w, molecules=len(sub), changed=changed, rank1_changed=r1, prior_coverage=round(float(np.mean(cover)), 3),
                 seconds=round(time.time() - t0, 1))
    Path(work, 'exp101_prior_audit.json').write_text(json.dumps(audit))
    print('[exp101 prior] applied:', json.dumps(audit), flush=True)


try:
    _exp101_prior()
except Exception:
    import traceback
    traceback.print_exc()
    print('[exp101 prior] failed: submission.csv kept', flush=True)
