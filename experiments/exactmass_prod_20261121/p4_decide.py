"""P4: ensemble weights and consensus rule, on the two panels that have a base order.

B3 = R10 exports (real public pipeline order, 512 external molecules; neural = public kit score stored there).
B2 = natural-product panel (base order = public fold-safe FPNet; neural kit = public recipe retrained without
     the panel, SPEC_KIT).
For every (rule, mix) the public consensus is applied with neural = a*z(kit) + b*z(HR); the table gives the MRR@25
difference against the base configuration (rule .25/.75, kit only) with a paired bootstrap CI.

    .cache/casmi-gpu/Scripts/python.exe -I -B experiments/exactmass_prod_20261121/p4_decide.py BENCH_MODEL [R10_TAG]
BENCH_MODEL: name of a bench-scope run (results/<name>_pairs.npy); R10_TAG: tag of results/r10_scores_<tag>.parquet
(default: the same name). Output: results/p4_decide_<name>.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / 'results'
SRC = HERE.parent / 'col_signals_20261120' / 'results'
EXT = HERE.parents[1] / 'research' / 'external' / 'fold_safe_fpnet_meta'
R10 = HERE.parent / 'r10_r8_confirmation_0479_gpu'
sys.path.insert(0, str(HERE))
import rankfuse as RF  # noqa: E402

MIXES = {'kit only': (1.0, 0.0), 'kit 2/3 + HR 1/3': (2 / 3, 1 / 3), 'kit 1/2 + HR 1/2': (0.5, 0.5),
         'kit 1/3 + HR 2/3': (1 / 3, 2 / 3), 'HR only': (0.0, 1.0)}
RULES = {'.25/.75': (0.25, 0.75), '.50/.75': (0.50, 0.75), '.75/.75': (0.75, 0.75), '1.0/.75': (1.0, 0.75),
         '2.0/.75': (2.0, 0.75), '1.0/1.0': (1.0, 1.0)}


def panel_groups(name):
    sm = pd.read_parquet(SRC / 'struct_meta.parquet', columns=['inchikey14', 'in_np_examples'])
    pm = pd.read_parquet(SRC / 'pool_meta.parquet', columns=['key'])
    ukey = np.concatenate([sm.inchikey14.values, pm.key.values])
    pairs = pd.read_parquet(SRC / 's3_pairs_s9b.parquet', columns=['q', 'c', 'SPEC_KIT'])
    pairs['hr'] = np.load(OUT / f'{name}_pairs.npy')
    pairs = pairs[sm.in_np_examples.values[pairs.q.values]].copy()
    pairs['molecule'] = sm.inchikey14.values[pairs.q.values]
    pairs['scorer_key'] = ukey[pairs.c.values]
    ids = pd.read_parquet(EXT / 'panel_metric_identities.parquet')
    sc = pd.read_parquet(EXT / 'panel_fpnet_scores.parquet')
    d = ids.merge(sc, on=['molecule', 'candidate_row', 'tier_row'], how='left').dropna(subset=['fold0_full'])
    e = d.groupby(['molecule', 'scorer_key'], as_index=False)['fold0_full'].max()
    e = e.merge(pairs.drop_duplicates(['molecule', 'scorer_key'])[['molecule', 'scorer_key', 'SPEC_KIT', 'hr']],
                on=['molecule', 'scorer_key'], how='inner')
    e['is_true'] = e.scorer_key == e.molecule
    ok = e.groupby('molecule').agg(t=('is_true', 'sum'), n=('is_true', 'size'))
    e = e[e.molecule.isin(ok.index[(ok.t == 1) & (ok.n >= 2)])]
    out = []
    for _, g in e.groupby('molecule', sort=True):
        g = g.sort_values('fold0_full', ascending=False, kind='stable')
        out.append((RF.zscore(g.SPEC_KIT.values), RF.zscore(g.hr.values), int(np.flatnonzero(g.is_true.values)[0])))
    return out


def r10_groups(tag, split=None):
    ev = pd.read_parquet(OUT / f'r10_scores_{tag}.parquet')
    labels = {d['molecule_id']: d for d in json.load(open(R10 / 'upload' / 'labels.json'))}
    out = []
    for mid, g in ev.groupby('molecule_id', sort=False):
        if split and labels[mid]['split'] != split:
            continue
        g = g.sort_values('baseline_rank', kind='stable')
        hit = np.flatnonzero(g.metric_key.values == labels[mid]['key'])
        out.append((RF.zscore(g.neural_score.values), RF.zscore(g.hr_score.values), int(hit[0]) if len(hit) else None))
    return out


def table(groups):
    ref = np.array([RF.rr_at25(RF.leader_safe_order(zk), ti) for zk, zh, ti in groups])
    base = np.array([RF.rr_at25(np.arange(len(zk)), ti) for zk, zh, ti in groups])
    res = {'n': len(groups), 'mrr_base_order': float(base.mean()), 'mrr_public_rule_kit': float(ref.mean())}
    for rn, (wt, wm) in RULES.items():
        for mn, (a, b) in MIXES.items():
            rr = np.array([RF.rr_at25(RF.leader_safe_order(a * zk + b * zh, wt, wm), ti) for zk, zh, ti in groups])
            d, ci = RF.paired_ci(rr - ref)
            res[f'{rn} | {mn}'] = dict(mrr=float(rr.mean()), top1=int((rr == 1).sum()), delta=d, ci95=ci,
                                       up=int((rr > ref + 1e-12).sum()), down=int((rr < ref - 1e-12).sum()))
    return res


def show(title, res):
    print(f"\n{title}: n={res['n']}  MRR base order {res['mrr_base_order']:.4f} | public rule with kit {res['mrr_public_rule_kit']:.4f}")
    print('   rule     ' + ''.join(f'{m:>26s}' for m in MIXES))
    for rn in RULES:
        print(f'   {rn:8s} ' + ''.join(f"{res[f'{rn} | {m}']['delta']:+.4f} [{res[f'{rn} | {m}']['ci95'][0]:+.3f},{res[f'{rn} | {m}']['ci95'][1]:+.3f}] "
                                        .rjust(26) for m in MIXES))


def main():
    name = sys.argv[1]
    tag = sys.argv[2] if len(sys.argv) > 2 else name
    out = {'B2 natural-product panel (FPNet order)': table(panel_groups(name)),
           'B3 R10 all 512 (real pipeline order)': table(r10_groups(tag)),
           'B3 R10 confirmation 384': table(r10_groups(tag, 'confirmation')),
           'B3 R10 calibration 128': table(r10_groups(tag, 'calibration'))}
    for k, v in out.items():
        show(k, v)
    (OUT / f'p4_decide_{name}.json').write_text(json.dumps(out, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
