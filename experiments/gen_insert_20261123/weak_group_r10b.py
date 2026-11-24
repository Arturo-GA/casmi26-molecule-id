"""GEN-INSERT, addendum 3 (2026-11-24): the generated candidates restricted to the "weak group" of the public 0.509
notebook (ishankarnick, virtual natural-product tier): lists with no library match >= 0.825, whose leader the external
library layer did not change, and with positive spectra only. Its author reports from leaderboard probes that in this
group the answer is at rank 1 or missing, and his own tier leaves these lists alone.

    .venv/Scripts/python.exe -I -X utf8 experiments/gen_insert_20261123/weak_group_r10b.py
Panel R (Codex's R10b; real lists of the public base 0.501, generator output of the pod, M050, leader formula).
Reads: where the answer sits inside and outside the group, and the paired MRR change of inserting the first K generated
structures with the requested formula (Tanimoto to the predicted fingerprint >= tau, not already in the list) at ranks
2..K+1, on the real lists and on the class-3 simulation (answer removed). Writes results/weak_group_r10b.json.
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
_spec = importlib.util.spec_from_file_location('gins_score', HERE / 'score.py')
S = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(S)
RP = S.RP
O = RP / 'outputs' / 'raw0501_runpod_l40s_fp16_empty_pool_v2'
RNG = np.random.default_rng(20261124)


def ci(x):
    x = np.asarray(x, float)
    if len(x) == 0:
        return [float('nan')] * 2
    b = x[RNG.integers(0, len(x), (4000, len(x)))].mean(1)
    return [float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))]


def insert_k(lst, keys, cands, tau, k):
    """cands: [(tanimoto, count, smiles, key)] best first -> (new list, inserted smiles)."""
    out, have = [], set(keys)
    for tani, _, smi, key in cands:
        if tani < tau or key in have:
            continue
        out.append(smi)
        have.add(key)
        if len(out) >= k:
            break
    return ([lst[0]] + out + lst[1:])[:25], out


def main():
    lab = pd.DataFrame(json.load(open(RP / 'panel' / 'labels' / 'all_labels.json', encoding='utf-8'))).set_index('molecule_id')
    L = pd.read_parquet(HERE / 'private' / 'lists_R.parquet').sort_values(['molecule_id', 'pos'])
    forms = pd.read_parquet(HERE / 'private' / 'formulas_R.parquet').set_index('molecule_id')
    lists = {m: g.smiles.tolist() for m, g in L.groupby('molecule_id')}
    ev = pd.read_parquet(O / 'final_candidate_evidence.parquet', columns=['molecule_id', 'library_max'])
    lm = ev.groupby('molecule_id').library_max.max().to_dict()
    pre = dict(pd.read_csv(O / 'submission_pre_apex_extlib.csv', dtype=str, keep_default_na=False).values)
    test = pd.read_parquet(ROOT / 'experiments' / 'mist_ft_20261123' / 'payload' / 'R_test.parquet', columns=['molecule_id', 'adduct'])
    # panel R has positive spectra only where the adduct ends in '+'
    po = test.assign(p=test.adduct.astype(str).str.strip().str.endswith('+')).groupby('molecule_id').p.all().to_dict()
    mols = sorted(lists)
    weak = np.array([(not lm.get(m, 0.0) >= 0.825) and pre.get(m, ';'.join(lists[m])).split(';')[0] == lists[m][0] and bool(po.get(m, False)) for m in mols])
    tp = {m: (None if forms.loc[m, 'tp'] < 0 else int(forms.loc[m, 'tp'])) for m in mols}
    gen = S.load_gen('R')
    out = {}
    print(f'panel R: lists {len(mols)} | weak group (no library match >= 0.825, leader untouched by the library layer, positive only): {int(weak.sum())}')
    for name, mask in (('weak group', weak), ('rest', ~weak)):
        ms = [m for m, w in zip(mols, mask) if w]
        n = len(ms)
        lead = sum(tp[m] == 0 for m in ms)
        tail = sum(tp[m] is not None and tp[m] >= 1 for m in ms)
        miss = sum(tp[m] is None for m in ms)
        base = float(np.mean([0.0 if tp[m] is None else 1.0 / (tp[m] + 1) for m in ms]))
        out[name] = dict(n=n, leader=lead, tail=tail, missing=miss, mrr=base)
        print(f'  {name:10s}: n {n} | answer at rank 1: {lead} ({lead / n:.1%}) | at ranks 2-25: {tail} ({tail / n:.1%}) | missing: {miss} ({miss / n:.1%}) | MRR {base:.4f} | MRR share from ranks 2-25: {base - lead / n:.4f}')
    rows = {}
    for b in (1, 2):
        for tau in (0.0, 0.5, 0.7):
            for k in (1, 3, 5):
                d_real, d_sim, n_ins, hit_rank = [], [], 0, []
                for m, w in zip(mols, weak):
                    if not w:
                        continue
                    lst = lists[m]
                    keys = [S.cand_c(s)[2] for s in lst]
                    t = tp[m]
                    tk = {lab.loc[m, 'key'], lab.loc[m, 'plain_key']}
                    base = 0.0 if t is None else 1.0 / (t + 1)
                    # real list: formula of the leader
                    rec = gen.get((m, 'M050', forms.loc[m, 'F1']))
                    new, ins = (lst, [])
                    if rec is not None:
                        new, ins = insert_k(lst, keys, S.ranked(rec, b), tau, k)
                    n_ins += bool(ins)
                    rr = 0.0
                    for i, s in enumerate(new):
                        if (s in lst and t is not None and lst.index(s) == t) or (s not in lst and S.cand_c(s)[2] in tk):
                            rr = 1.0 / (i + 1)
                            break
                    d_real.append(rr - base)
                    # class-3 simulation: the answer removed, formula of the new leader
                    if t is not None:
                        l2 = [s for i, s in enumerate(lst) if i != t]
                        k2 = [x for i, x in enumerate(keys) if i != t]
                        f = forms.loc[m, 'F1s']
                    else:
                        l2, k2, f = lst, keys, forms.loc[m, 'F1']
                    rec = gen.get((m, 'M050', f)) if isinstance(f, str) else None
                    rr2 = 0.0
                    if rec is not None and l2:
                        new2, ins2 = insert_k(l2, k2, S.ranked(rec, b), tau, k)
                        for i, s in enumerate(new2):
                            if s not in l2 and S.cand_c(s)[2] in tk:
                                rr2 = 1.0 / (i + 1)
                                hit_rank.append(i + 1)
                                break
                    d_sim.append(rr2)
                d_real, d_sim = np.array(d_real), np.array(d_sim)
                key = f'{32 * b} samples, tau {tau}, K {k}'
                rows[key] = dict(lists_with_insertion=int(n_ins), real=float(d_real.mean()), real_ci=ci(d_real), real_down=int((d_real < -1e-9).sum()), real_up=int((d_real > 1e-9).sum()),
                                 sim=float(d_sim.mean()), sim_ci=ci(d_sim), sim_hits=int((d_sim > 0).sum()), sim_hits_at_rank_2=int(sum(1 for r in hit_rank if r == 2)))
                r = rows[key]
                print(f"  {key:26s} | real lists: inserted in {n_ins}, delta {r['real']:+.4f} [{r['real_ci'][0]:+.4f},{r['real_ci'][1]:+.4f}] (up {r['real_up']} / down {r['real_down']})"
                      f" | answer removed: hits {r['sim_hits']} (at rank 2: {r['sim_hits_at_rank_2']}), gain {r['sim']:+.4f} [{r['sim_ci'][0]:+.4f},{r['sim_ci'][1]:+.4f}]")
    out['rules_in_weak_group'] = rows
    (HERE / 'results' / 'weak_group_r10b.json').write_text(json.dumps(out, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
