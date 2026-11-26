"""E3 / GEN v2 - follow-up of verify_census.py: the 19 R10b lists where the answer rank from formulas_R.tp (= lists_R.is_true)
differs from a match of lists_R.ik14 against the label keys (key, plain_key). Are they in the weak group, and do they move
the break-even? CPU, read-only. Writes runs/<UTC>_rankkeys/rank_keys.json.

    .venv\\Scripts\\python.exe -I -X utf8 experiments\\gen_v2_p1_census_20261126\\check_rank_keys.py
"""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import verify_census as V  # noqa: E402  (same folder; only its paths and break-even function are used)

STAMP = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
RUN = HERE / 'runs' / f'{STAMP}_rankkeys'


def main():
    P = V.P
    lab = pd.DataFrame(json.load(open(P['r10b_labels'], encoding='utf-8'))).set_index('molecule_id')
    L = pd.read_parquet(P['r10b_lists'], columns=['molecule_id', 'pos', 'ik14', 'is_true']).sort_values(['molecule_id', 'pos'])
    F = pd.read_parquet(P['r10b_forms'], columns=['molecule_id', 'tp']).set_index('molecule_id').tp
    lm = pd.read_parquet(P['r10b_evidence'], columns=['molecule_id', 'library_max']).groupby('molecule_id').library_max.max()
    pre = pd.read_csv(P['r10b_pre'], dtype=str, keep_default_na=False).set_index('molecule_id').iloc[:, 0]
    te = pd.read_parquet(P['r10b_test'], columns=['molecule_id', 'adduct'])
    allpos = te.adduct.astype(str).str.strip().str.endswith('+').groupby(te.molecule_id).all()
    Ls = pd.read_parquet(P['r10b_lists'], columns=['molecule_id', 'pos', 'smiles']).sort_values(['molecule_id', 'pos'])
    first = Ls.groupby('molecule_id').smiles.first()
    rows, rk_tp, rk_key, weak, isnp = [], {}, {}, {}, {}
    for m, g in L.groupby('molecule_id'):
        t = int(F[m])
        rk_tp[m] = None if t < 0 else t + 1
        tk = {lab.loc[m, 'key'], lab.loc[m, 'plain_key']}
        hit = [j + 1 for j, k in enumerate(g.ik14) if k in tk]
        rk_key[m] = hit[0] if hit else None
        lp = pre[m].split(';')[0] if m in pre.index else first[m]
        weak[m] = (not lm.get(m, 0.0) >= 0.825) and lp == first[m] and bool(allpos.get(m, False))
        isnp[m] = bool(lab.loc[m, 'is_np'])
        if rk_tp[m] != rk_key[m]:
            rows.append(dict(molecule_id=m, rank_tp=rk_tp[m], rank_label_keys=rk_key[m], weak=weak[m], np=isnp[m]))
    wk = [m for m in sorted(rk_tp) if weak[m]]
    rng = V.np.random.default_rng(11)
    out = dict(discrepancies=len(rows), in_weak_group=sum(r['weak'] for r in rows), in_weak_np=sum(r['weak'] and r['np'] for r in rows),
               kinds=pd.DataFrame(rows).assign(kind=lambda d: d.apply(lambda r: 'tp_absent_keys_found' if pd.isna(r.rank_tp) else
                                                                    ('tp_found_keys_absent' if pd.isna(r.rank_label_keys) else 'different_rank'), axis=1)
                                               ).groupby(['kind', 'weak']).size().reset_index(name='n').to_dict('records') if rows else [],
               rows=rows,
               B1_with_label_key_ranks=V.breakeven([rk_key[m] for m in wk], rng),
               B2_with_label_key_ranks=V.breakeven([rk_key[m] for m in wk if isnp[m]], rng))
    RUN.mkdir(parents=True, exist_ok=True)
    (RUN / 'rank_keys.json').write_text(json.dumps(out, indent=1, default=str), encoding='utf-8')
    for k in ('B1_with_label_key_ranks', 'B2_with_label_key_ranks'):
        b = out[k]
        print(k, 'n', b['n'], 'absent', b['absent'], {t: round(b[t]['pi_star'], 4) for t in ('slot3_v1_not_inserted', 'slot3_v1_inserted', 'slot2_v1_alone')})
    print('discrepancies', out['discrepancies'], '| in weak group', out['in_weak_group'], '| weak NP', out['in_weak_np'])
    print(out['kinds'])
    print('written', RUN / 'rank_keys.json')


if __name__ == '__main__':
    main()
