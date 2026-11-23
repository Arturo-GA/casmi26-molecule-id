"""MIST-FT: compare the public MIST checkpoint (Z) with the fine-tuned arms (M mixed, T timsTOF only) on every bench.

    .venv/Scripts/python.exe -X utf8 experiments/mist_ft_20261123/score_ft.py [ARM ...]      (default: Z M T, those present)
Reads results/fp/fp_<SET>_<ARM>.npz (bit probabilities per molecule and formula, written by the pod, no identities):
 H  held-out molecules with the true formula -> fingerprint similarity and the isomer bench (I)
 E  clean enveda-180 lists, A  R10 lists, B  natural-product panel lists -> MIST alone, fusion, leader rules
 C  visible test (no labels) -> how many leaders each rule would change
Truth stays on this PC. Every result is split by whether the true molecule is in MassSpecGym train (memory).
Writes results/score_ft.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FB = ROOT / 'experiments' / 'frigid_bench_20261123'
TIMS = ROOT / 'experiments' / 'ice_tims_20261123'
FT = ROOT / 'experiments' / 'ice_ft_own_20261123'
R10 = ROOT / 'experiments' / 'r10_r8_confirmation_0479_gpu'
sys.path.insert(0, str(FB))
import mist_rank_score as MR  # noqa: E402  (cand, mist_scores, standalone, fusion, leader_rules)

FP = HERE / 'results' / 'fp'


def tani(a, b):
    return (a & b).sum(-1) / np.maximum((a | b).sum(-1), 1)


def load(s, arm):
    p = FP / f'fp_{s}_{arm}.npz'
    return dict(np.load(p)) if p.exists() else None


def lists_bench(name, lists, tp, tk, z, seen, out, arm):
    S = MR.mist_scores(lists, z)
    mols = sorted(S)
    res = {}
    groups = {'all': set(mols), 'in MassSpecGym train': {m for m in mols if tk.get(m) in seen}, 'NOT in MassSpecGym train': {m for m in mols if tk.get(m) not in seen}}
    for g, gs in groups.items():
        ms = [m for m in mols if m in gs]
        if len(ms) < 20:
            continue
        st = MR.standalone({m: S[m] for m in ms}, tp)
        safe = MR.fusion(S, tp, ms, 'safe', 10, 0.5)
        free = MR.fusion(S, tp, ms, 'free', 10, 0.5)
        rules = {f"{r['tau']},{r['delta']}": r for r in MR.leader_rules(S, tp, ms)}
        res[g] = dict(n=len(ms), leader_top1=float(np.mean([tp.get(m) == 0 for m in ms])), alone=st, safe=safe, free=free, rules=rules)
        r1, r2 = rules['0.0,0.1'], rules['0.0,0.2']
        print(f"  {name} [{g}] n {len(ms)} | leader correct {res[g]['leader_top1']:.1%} | MIST alone top-1 {st.get('top1', float('nan')):.1%} MRR {st.get('mrr', float('nan')):.3f} "
              f"| safe {safe['delta']:+.4f} [{safe['ci'][0]:+.4f},{safe['ci'][1]:+.4f}] {safe['up']}/{safe['down']} | free {free['delta']:+.4f} [{free['ci'][0]:+.4f},{free['ci'][1]:+.4f}] "
              f"leaders +{free['leader_gained']}/-{free['leader_lost']} | swap margin 0.1: {r1['changed']} +{r1['gained']}/-{r1['lost']} | margin 0.2: {r2['changed']} +{r2['gained']}/-{r2['lost']}")
    if 'all' in res:
        print('      leader swap rules [min score, margin -> changed +gained/-lost]: ' + ' | '.join(
            f"{k}: {res['all']['rules'][k]['changed']} +{res['all']['rules'][k]['gained']}/-{res['all']['rules'][k]['lost']}" for k in ('0.0,0.15', '0.0,0.3', '0.8,0.0', '0.8,0.1', '0.9,0.0', '0.9,0.05')))
    out[f'{name}|{arm}'] = res
    rows = [dict(molecule_id=m, pos=k, mist=S[m][0][k], key=S[m][1][k], is_true=tp.get(m) == k) for m in S for k in range(len(lists[m]))]
    (HERE / 'private').mkdir(exist_ok=True)
    pd.DataFrame(rows).to_parquet(HERE / 'private' / f'rank_{name}_{arm}.parquet', index=False)
    return S


def main():
    arms = sys.argv[1:] or [a for a in ('Z', 'M', 'T') if (FP / f'fp_H_{a}.npz').exists()]
    keys = pd.read_parquet(FB / 'results' / 'mist' / 'mist_ref_keys.parquet')
    seen = set(keys[(keys.source == 'msg') & (keys.split == 'train')].inchikey)
    truth = pd.read_parquet(FB / 'private' / 'frigid_truth.parquet').set_index('molecule_id')
    it = pd.read_parquet(FT / 'private' / 'I_truth.parquet').set_index('molecule_id')
    isub = pd.read_csv(FT / 'payload' / 'I_sub.csv')
    ilists = {r.molecule_id: str(r.smiles).split(';') for r in isub.itertuples(index=False)}
    out = {}
    for arm in arms:
        print(f'\n################ arm {arm}')
        z = load('H', arm)
        if z is not None:
            sel = (z['tag'] == 'true') & z['ok']
            ids, P = z['molecule_id'][sel], z['p_spec'][sel].astype(np.float32)
            T = np.zeros((len(ids), 4096), bool)
            for i, m in enumerate(ids):
                T[i, list(truth.loc[m, 'true_bits'])] = True
            grp = np.array([truth.loc[m, 'group'] for m in ids])
            sn = np.array([truth.loc[m, 'ik14'] in seen for m in ids])
            k = np.rint(P.sum(1)).astype(int)
            on_k = np.zeros_like(T)
            for i in range(len(P)):
                on_k[i, np.argsort(-P[i])[:max(k[i], 1)]] = True
            res = {}
            for name, mask in (('e180', grp == 'e180'), ('np all', grp == 'np'), ('np in MassSpecGym train', (grp == 'np') & sn), ('np NOT in MassSpecGym train', (grp == 'np') & ~sn)):
                t1, t2 = tani(P[mask] >= 0.187, T[mask]), tani(on_k[mask], T[mask])
                res[name] = dict(n=int(mask.sum()), tanimoto_thr0187=float(t1.mean()), tanimoto_topk=float(t2.mean()), share_ge_0_5=float((t2 >= 0.5).mean()), share_ge_0_7=float((t2 >= 0.7).mean()))
                print(f"  fingerprint {name:28s} n {int(mask.sum()):4d} | Tanimoto p>=0.187 {t1.mean():.3f} | top-K(sum p) {t2.mean():.3f} | >=0.5 {(t2 >= 0.5).mean():.0%} | >=0.7 {(t2 >= 0.7).mean():.0%}")
            out[f'fingerprint|{arm}'] = res
            # isomer bench: every decoy shares the true formula
            zz = dict(molecule_id=z['molecule_id'][sel], ok=z['ok'][sel], p_spec=z['p_spec'][sel])
            zz['tag'] = np.array([MR.cand(ilists[m][int(it.loc[m, 'pos'])])[0] for m in zz['molecule_id']])
            S = MR.mist_scores({m: ilists[m] for m in zz['molecule_id']}, zz)
            tp = {m: int(it.loc[m, 'pos']) for m in S}
            res = {}
            for name, cond in (('e180', lambda m: it.loc[m, 'group'] == 'e180'), ('np all', lambda m: it.loc[m, 'group'] == 'np'),
                               ('np NOT in MassSpecGym train', lambda m: it.loc[m, 'group'] == 'np' and it.loc[m, 'ik14'] not in seen)):
                ms = [m for m in S if cond(m) and np.isfinite(S[m][0][tp[m]])]
                st = MR.standalone({m: S[m] for m in ms}, tp)
                res[name] = st
                print(f"  isomers     {name:28s} n {st['n']:4d} | top-1 {st['top1']:.1%} | top-3 {st['top3']:.1%} | MRR {st['mrr']:.3f}")
            out[f'isomers|{arm}'] = res
        z = load('E', arm)
        if z is not None:
            el = pd.read_parquet(FT / 'private' / 'E_lists.parquet').sort_values(['molecule_id', 'pos'])
            lists = {m: g.smiles.tolist() for m, g in el.groupby('molecule_id')}
            tp = {m: (int(g.pos[g.is_true].iloc[0]) if g.is_true.any() else None) for m, g in el.groupby('molecule_id')}
            tk = {m: (g.key[g.is_true].iloc[0][:14] if g.is_true.any() else None) for m, g in el.groupby('molecule_id')}
            lists_bench('E', lists, tp, tk, z, seen, out, arm)
        z = load('A', arm)
        if z is not None:
            ckeys = json.load(open(R10 / 'post_run_candidate_keys.json'))
            labels = {d['molecule_id']: d for d in json.load(open(R10 / 'upload' / 'labels.json'))}
            sub = pd.read_csv(TIMS / 'payload' / 'A_sub.csv')
            lists = {r.molecule_id: str(r.smiles).split(';') for r in sub.itertuples(index=False)}
            tp = {}
            for m, sm in lists.items():
                pos = [i for i, s in enumerate(sm) if ckeys.get(s) == labels[m]['key']]
                tp[m] = pos[0] if pos else None
            tk = {m: (MR.cand(lists[m][tp[m]])[2] if tp[m] is not None else labels[m]['key'][:14]) for m in lists}
            lists_bench('A', lists, tp, tk, z, seen, out, arm)
        z = load('B', arm)
        if z is not None:
            bl = pd.read_parquet(TIMS / 'private' / 'B_lists.parquet').sort_values(['molecule_id', 'pos'])
            lists = {m: g.smiles.tolist() for m, g in bl.groupby('molecule_id')}
            tp = {m: (int(g.pos[g.is_true].iloc[0]) if g.is_true.any() else None) for m, g in bl.groupby('molecule_id')}
            tk = {m: (MR.cand(g.smiles[g.is_true].iloc[0])[2] if g.is_true.any() else None) for m, g in bl.groupby('molecule_id')}
            lists_bench('B', lists, tp, tk, z, seen, out, arm)
        z = load('C', arm)
        if z is not None:
            sub = pd.read_csv(TIMS / 'payload' / 'C_sub.csv')
            lists = {r.molecule_id: str(r.smiles).split(';') for r in sub.itertuples(index=False)}
            S = MR.mist_scores(lists, z)
            lead = np.array([S[m][0][0] for m in sorted(S)])
            v10 = [S[m][0][:10] for m in sorted(S)]
            best = np.array([np.nanmax(v) if np.isfinite(v).any() else np.nan for v in v10])
            arg = np.array([int(np.nanargmax(v)) if np.isfinite(v).any() else -1 for v in v10])
            ok = np.isfinite(lead) & np.isfinite(best)
            ch = {f'{d}': int((ok & (arg != 0) & (best - lead >= d)).sum()) for d in (0.0, 0.1, 0.2, 0.3)}
            out[f'C|{arm}'] = dict(lists=len(S), leader_scored=float(np.isfinite(lead).mean()), mist_prefers_leader=float(np.mean(arg[ok] == 0)), leaders_changed_by_margin=ch,
                                   leader_score_quantiles=np.nanquantile(lead, [0.1, 0.5, 0.9]).tolist(), best_score_quantiles=np.nanquantile(best, [0.1, 0.5, 0.9]).tolist())
            print(f"  C (visible test) lists {len(S)} | MIST prefers the list leader {np.mean(arg[ok] == 0):.1%} | leaders changed by margin {ch} | leader score 10/50/90 {np.round(np.nanquantile(lead, [0.1, 0.5, 0.9]), 3).tolist()} "
                  f"| best of 10: {np.round(np.nanquantile(best, [0.1, 0.5, 0.9]), 3).tolist()}")
            rows = [dict(molecule_id=m, pos=k, mist=S[m][0][k], key=S[m][1][k]) for m in S for k in range(len(lists[m]))]
            pd.DataFrame(rows).to_parquet(HERE / 'private' / f'rank_C_{arm}.parquet', index=False)
    (HERE / 'results' / 'score_ft.json').write_text(json.dumps(out, indent=1, default=float), encoding='utf-8')


if __name__ == '__main__':
    main()
