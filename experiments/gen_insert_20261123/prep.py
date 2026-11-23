"""GEN-INSERT: formula step and generation inputs (PROTOCOL.txt, sections FORMULA and GENERACION).

    .venv/Scripts/python.exe -I -X utf8 experiments/gen_insert_20261123/prep.py
For every list of panel R (Codex's R10b, real final lists of the public base 0.501) and of the fixed E sub-sample
(first 400 clean enveda-180 kit lists): the formulas the notebook would know (F1 = leader's formula, F2 = rank-weighted
vote of the first 10), the same on the list without the answer (class-3 simulation: F1s, F2s) and the true formula FT
when a candidate of the list carries it. One generation row per distinct (molecule, arm, formula); input fingerprint =
the K most probable MIST bits, K = rounded sum of probabilities (the convention of addendum C).
Writes payload/gen_in_{R,R256,E}.parquet (no labels: molecule_id, variant, formula, fp_bits), private/lists_{R,E}.parquet
(per-candidate table with the truth flag: stays on this PC) and results/formula_step.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FB = ROOT / 'experiments' / 'frigid_bench_20261123'
MF = ROOT / 'experiments' / 'mist_ft_20261123'
R = ROOT / 'experiments' / 'r10b_external_np_0501'
O = R / 'outputs' / 'raw0501_runpod_l40s_fp16_empty_pool_v2'
sys.path.insert(0, str(FB))
from mist_rank_score import cand  # noqa: E402

_C = {}


def cand_c(s):
    if s not in _C:
        _C[s] = cand(s)
    return _C[s]


def vote(forms):
    """F1 = formula of the leader; F2 = formula with the largest sum of 1/(3+rank) over the first 10."""
    forms = [f for f in forms]
    f1 = next((f for f in forms[:1] if f), None)
    w = {}
    for i, f in enumerate(forms[:10]):
        if f:
            w[f] = w.get(f, 0.0) + 1.0 / (3 + i + 1)
    f2 = max(w, key=lambda f: (w[f], -forms.index(f))) if w else None
    return f1, f2


def topk_bits(p):
    p = p.astype(np.float32)
    k = max(int(np.rint(float(p.sum()))), 1)
    return sorted(int(b) for b in np.argsort(-p, kind='stable')[:k])


def panel(name, lists, truth_pos, truth_formula, arms, fp_dir, tag):
    """lists: mol -> [smiles]; truth_pos: mol -> index or None; truth_formula: mol -> formula."""
    rows, per = [], []
    for m in sorted(lists):
        sm = lists[m]
        cs = [cand_c(s) for s in sm]
        forms = [c[0] for c in cs]
        t = truth_pos[m]
        f1, f2 = vote(forms)
        sim = [f for i, f in enumerate(forms) if i != t]
        f1s, f2s = vote(sim)
        ft = truth_formula[m]
        per.append(dict(molecule_id=m, n=len(sm), tp=-1 if t is None else int(t), F1=f1, F2=f2, F1s=f1s, F2s=f2s, FT=ft, ft_in_list=ft in set(forms),
                        ft_in_sim=ft in set(sim), n_formulas=len({f for f in forms if f})))
        for i, (s, c) in enumerate(zip(sm, cs)):
            rows.append(dict(molecule_id=m, pos=i, smiles=s, formula=c[0], ik14=c[2], is_true=(t == i)))
    per = pd.DataFrame(per)
    pd.DataFrame(rows).to_parquet(HERE / 'private' / f'lists_{name}.parquet', index=False)
    per.to_parquet(HERE / 'private' / f'formulas_{name}.parquet', index=False)

    present, absent = per[per.tp >= 0], per[(per.tp < 0) & per.FT.notna()]      # absent lists without a known true formula are not counted here
    tail = per[per.tp >= 1]
    st = dict(lists=int(len(per)), answer_in_list=int(len(present)), leader_correct=int((per.tp == 0).sum()), tail=int(len(tail)), really_absent=int((per.tp < 0).sum()),
              formulas_per_list=float(per.n_formulas.mean()), lists_with_one_formula=int((per.n_formulas == 1).sum()),
              real_absent=dict(n=int(len(absent)), F1_is_FT=float((absent.F1 == absent.FT).mean()) if len(absent) else None,
                               F2_is_FT=float((absent.F2 == absent.FT).mean()) if len(absent) else None, FT_in_list=float(absent.ft_in_list.mean()) if len(absent) else None),
              simulated=dict(n=int(len(per)), F1s_is_FT=float((per.F1s == per.FT).mean()), F2s_is_FT=float((per.F2s == per.FT).mean()), FT_in_list=float(per.ft_in_sim.mean())),
              simulated_leader_was_answer=dict(n=int((per.tp == 0).sum()), F1s_is_FT=float((per[per.tp == 0].F1s == per[per.tp == 0].FT).mean())),
              tail_lists=dict(n=int(len(tail)), F1_is_FT=float((tail.F1 == tail.FT).mean()) if len(tail) else None, F2_is_FT=float((tail.F2 == tail.FT).mean()) if len(tail) else None))
    print(f"\n#### {name}: lists {st['lists']} | answer in list {st['answer_in_list']} (leader {st['leader_correct']}, ranks 2-25 {st['tail']}) | really absent {st['really_absent']}"
          f" | formulas per list {st['formulas_per_list']:.2f} (one formula: {st['lists_with_one_formula']})")
    ra, si, tl = st['real_absent'], st['simulated'], st['tail_lists']
    if ra['n']:
        print(f"  really absent ({ra['n']}): F1 = true formula {ra['F1_is_FT']:.1%} | F2 = true {ra['F2_is_FT']:.1%} | true formula among the list's {ra['FT_in_list']:.1%}")
    print(f"  class-3 simulation ({si['n']}): F1s = true formula {si['F1s_is_FT']:.1%} | F2s = true {si['F2s_is_FT']:.1%} | true formula still in the list {si['FT_in_list']:.1%}"
          f" | where the leader was the answer ({st['simulated_leader_was_answer']['n']}): {st['simulated_leader_was_answer']['F1s_is_FT']:.1%}")
    if tl['n']:
        print(f"  answer at ranks 2-25 ({tl['n']}): F1 = true formula {tl['F1_is_FT']:.1%} | F2 = true {tl['F2_is_FT']:.1%}")

    gen = []
    for arm in arms:
        z = np.load(fp_dir / f'fp_{tag}_{arm}.npz')
        pos = {(m, t): i for i, (m, t) in enumerate(zip(z['molecule_id'], z['tag'])) if z['ok'][i]}
        P = z['p_spec']
        miss = 0
        for r in per.itertuples(index=False):
            want = []
            for f in (r.F1, r.F2, r.F1s, r.F2s, r.FT):
                if f and f not in want:
                    want.append(f)
            for f in want:
                if (r.molecule_id, f) not in pos:
                    miss += f != r.FT          # the true formula has no fingerprint when no candidate carries it
                    continue
                gen.append(dict(molecule_id=r.molecule_id, variant=f'{arm}|{f}', formula=f, fp_bits=topk_bits(P[pos[(r.molecule_id, f)]])))
        print(f'  arm {arm}: generation rows so far {len(gen)} | list formulas without a fingerprint {miss}')
    gen = pd.DataFrame(gen)
    st['generation_rows'] = int(len(gen))
    st['bits_per_row'] = float(gen.fp_bits.map(len).mean())
    return per, gen, st


def main():
    (HERE / 'payload').mkdir(exist_ok=True)
    (HERE / 'private').mkdir(exist_ok=True)
    (HERE / 'results').mkdir(exist_ok=True)
    out = {}

    # ---- R: Codex's external panel, real lists of the public base 0.501
    lab = pd.DataFrame(json.load(open(R / 'panel' / 'labels' / 'all_labels.json', encoding='utf-8'))).set_index('molecule_id')
    sub = pd.read_csv(O / 'submission.csv', dtype=str, keep_default_na=False)
    lists = {m: s.split(';') for m, s in zip(sub.molecule_id, sub.smiles) if s}
    ev = pd.read_parquet(O / 'final_candidate_evidence.parquet', columns=['molecule_id', 'smiles', 'metric_key'])
    key_of = {(m, s): k for m, s, k in zip(ev.molecule_id, ev.smiles, ev.metric_key)}
    tp, tp_plain = {}, {}
    for m, c in lists.items():
        pos = [i for i, s in enumerate(c) if key_of.get((m, s)) == lab.loc[m, 'key']]
        tp[m] = pos[0] if pos else None
        pos2 = [i for i, s in enumerate(c) if cand_c(s)[2] == lab.loc[m, 'plain_key']]
        tp_plain[m] = pos2[0] if pos2 else None
    print('R: truth position by the pipeline key vs by plain InChIKey14: differ in', sum(tp[m] != tp_plain[m] for m in lists), 'of', len(lists), 'lists')
    tf = {m: cand_c(lab.loc[m, 'smiles'])[0] for m in lists}
    print('R: label formula equals the formula recomputed from the label SMILES in', sum(tf[m] == lab.loc[m, 'formula'] for m in lists), 'of', len(lists))
    per, gen, st = panel('R', lists, tp, tf, ['M050'], MF / 'results' / 'fp', 'R')
    gen.to_parquet(HERE / 'payload' / 'gen_in_R.parquet', index=False)
    # sample-scaling arm: first 240 molecules by id whose true formula has a fingerprint
    have = set(zip(gen.molecule_id, gen.formula))
    pick = [m for m in sorted(lists) if (m, tf[m]) in have][:240]
    g256 = gen[[(m, f) in {(p, tf[p]) for p in pick} for m, f in zip(gen.molecule_id, gen.formula)]].copy()
    g256['variant'] = g256.variant + '|n256'
    g256.to_parquet(HERE / 'payload' / 'gen_in_R256.parquet', index=False)
    st['scaling_rows'] = int(len(g256))
    print(f"  R: generation rows {len(gen)} (per molecule {len(gen) / len(per):.2f}) | bits per row {st['bits_per_row']:.1f} | sample-scaling rows {len(g256)}")
    out['R'] = st

    # ---- E: clean enveda-180 kit lists, fixed sub-sample (first 400 identifiers)
    el = pd.read_parquet(ROOT / 'experiments' / 'ice_ft_own_20261123' / 'private' / 'E_lists.parquet').sort_values(['molecule_id', 'pos'])
    ids = sorted(el.molecule_id.unique())[:400]
    el = el[el.molecule_id.isin(set(ids))]
    lists = {m: g.smiles.tolist() for m, g in el.groupby('molecule_id')}
    tp = {m: (int(g.pos[g.is_true].iloc[0]) if g.is_true.any() else None) for m, g in el.groupby('molecule_id')}
    truth = pd.read_parquet(ROOT / 'experiments' / 'ice_ft_own_20261123' / 'private' / 'E_truth.parquet') if (ROOT / 'experiments' / 'ice_ft_own_20261123' / 'private' / 'E_truth.parquet').exists() else None
    tf = {}
    for m in lists:
        if tp[m] is not None:
            tf[m] = cand_c(lists[m][tp[m]])[0]
        elif truth is not None and m in set(truth.molecule_id):
            tf[m] = cand_c(truth.set_index('molecule_id').loc[m, 'smiles'])[0]
        else:
            tf[m] = None
    print('\nE: lists', len(lists), '| without a known true formula (answer absent and no truth table):', sum(v is None for v in tf.values()))
    per, gen, st = panel('E', lists, tp, tf, ['M050', 'M'], MF / 'results' / 'fp', 'E')
    gen.to_parquet(HERE / 'payload' / 'gen_in_E.parquet', index=False)
    print(f"  E: generation rows {len(gen)} (per molecule and arm {len(gen) / len(per) / 2:.2f}) | bits per row {st['bits_per_row']:.1f}")
    out['E'] = st
    (HERE / 'results' / 'formula_step.json').write_text(json.dumps(out, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
