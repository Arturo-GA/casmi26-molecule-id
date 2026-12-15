"""Apply the protocol criterion to every evaluated signal / variant and write results/criterion.csv.

Criterion (PROTOCOL.txt, unchanged by Enmienda 1): a signal passes when it improves P with IC95 > 0 and at least
one F panel with IC95 > 0, with no loss on the other F panel (delta >= -0.002). Applied per view (ISO, ISO+, TOP,
feature-add ISO+, rankers ISO). Transductive signals only have P (S2 / SX): they pass with P IC95 > 0 in SX and a
non-negative S2 delta, and are flagged as P-only evidence.
Enmienda 2 (3-dic ~15:30 UTC): the ISO+ view (and its feature-add / rank-blend / ablation rows) used the leaky
pool NP-likeness (NaN for every answer); those rows are kept for the record with verdict 'contaminada'. The
corrected view is ISO+r (RDKit NP-likeness for every candidate).
Enmienda 3 (K01/K02): KR-* = K01 robustness variants (results/knn_robust/robust.csv), KFEAT-ISO+r = K01 neighbour
profile as base features (feat.csv), STACK-<base> = signals on top of ISO+r or ISO+r+K01 (results/stack/*.csv).
Enmiendas 4-8b (F03): BUNDLE-feat/zmean, BUNCTL-ISO+r (nulls), BUNMORE-ISO+r/TOP (seeds, TOP feature-add),
STAGE2-ISO+r/TOP (stage 2 on a fixed list), TOPSTACK and TOPSTACK-nolib (top-30 re-ranker).
Enmiendas 9-10: LAYER-A/B (isomer layer over full bases), BUNLOO-ISO+r (group ablation).
Controls (null shuffle, kn_ntan, kn_n5, ctl_only) get the suffix ' (control)': passing there means confounding.
"""
import glob
import json
import sys
from pathlib import Path

import pandas as pd

sys.stdout.reconfigure(encoding='utf-8')
HERE = Path(__file__).parent
R = HERE / 'results'


def verdict(row):
    p_ok = row.get('PS2_lo', -1) > 0
    f1_ok, f2_ok = row.get('F1S2_lo', -1) > 0, row.get('F2S2_lo', -1) > 0
    f1_nl, f2_nl = row.get('F1S2', -1) >= -0.002, row.get('F2S2', -1) >= -0.002
    if p_ok and ((f1_ok and f2_nl) or (f2_ok and f1_nl)):
        return 'PASA'
    if p_ok or f1_ok or f2_ok or row.get('ALL_lo', -1) > 0:
        return 'parcial'
    if max(row.get('PS2_hi', 0), row.get('F1S2_hi', 0), row.get('F2S2_hi', 0)) < 0:
        return 'empeora'
    return 'nulo'


def main():
    rows = []
    for f in sorted(glob.glob(str(R / 'wave1' / '*.csv'))):
        if Path(f).name.startswith('featadd_'):
            t = pd.read_csv(f)
            stem = Path(f).stem.replace('featadd_', '')
            summ = R / 'wave1' / f'{stem}.csv'
            rd = summ.exists() and (pd.read_csv(summ, usecols=['view']).view == 'ISO+r').any()
            for name, g in t.groupby('name'):
                d = {r.panel + (r.scenario if isinstance(r.scenario, str) else ''): r for r in g.itertuples()}
                row = dict(source=Path(f).stem, view='FEATADD-ISO+r' if rd else 'FEATADD-ISO+', name=name)
                for k, r in d.items():
                    row[k] = r.delta; row[k + '_lo'] = r.lo; row[k + '_hi'] = r.hi; row[k + '_rl'] = f'{r.rescues}/{r.losses}'
                rows.append(row)
            continue
        t = pd.read_csv(f)
        for r in t.to_dict('records'):
            r['source'] = Path(f).stem
            r['name'] = r['name'].split('_', 1)[1] if r['name'].split('_', 1)[0] in ('ISO', 'ISO+', 'ISO+r', 'TOP') else r['name']
            if r['source'] == 'bt_misc_flav' and r['name'].startswith('fl_'):
                continue        # computed with the polarity bug (cache renamed); valid rerun in flav.csv
            rows.append(r)
    f = R / 'rankers' / 'rankers.json'
    if f.exists():
        for name, recs in json.load(open(f)).items():
            if name == 'base_iso':
                continue
            row = dict(source='rankers', view='RANK-ISO', name=name)
            for r in recs:
                k = r['panel'] + (r['scenario'] or '')
                row[k] = r['delta']; row[k + '_lo'] = r['lo']; row[k + '_hi'] = r['hi']; row[k + '_rl'] = f"{r['rescues']}/{r['losses']}"
            rows.append(row)
    def long_to_row(g, **meta):
        row = dict(meta)
        for r in g.itertuples():
            k = r.panel + (r.scenario if isinstance(r.scenario, str) else '')
            row[k] = r.delta; row[k + '_lo'] = r.lo; row[k + '_hi'] = r.hi; row[k + '_rl'] = f'{r.rescues}/{r.losses}'
        return row

    for f in sorted(glob.glob(str(R / 'rankblend' / 'rankblend_*.csv'))):
        t = pd.read_csv(f)
        for (view, name, keep), g in t.groupby(['view', 'name', 'keep']):
            rows.append(long_to_row(g, source=Path(f).stem, view=f'RB-{view}-keep{keep}', name=name))
    f = R / 'ablation' / 'ablation.csv'
    if f.exists():
        t = pd.read_csv(f)
        for (ref, var), g in t.groupby(['ref', 'variant']):
            rows.append(long_to_row(g, source='ablation', view=f'ABL-vs-{ref}', name=var))
    f = R / 'knn_robust' / 'robust.csv'
    if f.exists():
        t = pd.read_csv(f)
        for (view, name), g in t.groupby(['view', 'name'], sort=False):
            rows.append(long_to_row(g, source='knn_robust', view=f'KR-{view}', name=name))
    f = R / 'knn_robust' / 'feat.csv'
    if f.exists():
        t = pd.read_csv(f)
        for name, g in t.groupby('name', sort=False):
            rows.append(long_to_row(g, source='knn_feat', view='KFEAT-ISO+r', name=name))
    for f in sorted(glob.glob(str(R / 'stack' / '*.csv'))):
        t = pd.read_csv(f)
        for (base, name), g in t.groupby(['base', 'test'], sort=False):
            rows.append(long_to_row(g, source='stack_' + Path(f).stem, view=f'STACK-{base}', name=name))
    # F03 (Enmiendas 4-8b): bundles as base features or z-mean (BUNDLE-*), their null controls (BUNCTL), more seeds
    # and TOP feature-add (BUNMORE-*), stage-2 on a fixed list (STAGE2-*), top-30 re-ranker with/without library
    # features (TOPSTACK, TOPSTACK-nolib). The TOP rows carry S1 keys too; the verdict below only reads S2 keys.
    f = R / 'bundle' / 'bundle.csv'
    if f.exists():
        t = pd.read_csv(f)
        for (name, mode), g in t.groupby(['name', 'mode'], sort=False):
            rows.append(long_to_row(g, source='bundle', view=f'BUNDLE-{mode}', name=name))
    f = R / 'bundle' / 'bundle_ctl.csv'
    if f.exists():
        t = pd.read_csv(f)
        for name, g in t.groupby('name', sort=False):
            rows.append(long_to_row(g, source='bundle_ctl', view='BUNCTL-ISO+r', name=name))
    f = R / 'bundle' / 'bundle_more.csv'
    if f.exists():
        t = pd.read_csv(f)
        for (view, name), g in t.groupby(['view', 'name'], sort=False):
            rows.append(long_to_row(g, source='bundle_more', view=f'BUNMORE-{view}', name=name))
    f = R / 'stage2' / 'stage2.csv'
    if f.exists():
        t = pd.read_csv(f)
        for (view, name), g in t.groupby(['view', 'name'], sort=False):
            rows.append(long_to_row(g, source='stage2', view=f'STAGE2-{view}', name=name))
    for stem, view in [('top_stack', 'TOPSTACK'), ('top_stack_nolib', 'TOPSTACK-nolib')]:
        f = R / 'bundle' / f'{stem}.csv'
        if f.exists():
            t = pd.read_csv(f)
            for name, g in t.groupby('name', sort=False):
                rows.append(long_to_row(g, source=stem, view=view, name=name))
    # Enmiendas 9-10: isomer layer over full bases A/B (LAYER-*) and group ablation of BUN2 (BUNLOO-ISO+r).
    # The gated / continuous / leader-protected layers (Enmiendas 11-13) are judged by their own rule on the P
    # class mix (results/iso_layer/*_rule.json), not by this table.
    f = R / 'iso_layer' / 'iso_layer.csv'
    if f.exists():
        t = pd.read_csv(f)
        for (base, name), g in t.groupby(['base', 'test'], sort=False):
            rows.append(long_to_row(g, source='iso_layer', view=f'LAYER-{base}', name=name))
    f = R / 'bundle' / 'bundle_loo.csv'
    if f.exists():
        t = pd.read_csv(f)
        for name, g in t.groupby('name', sort=False):
            rows.append(long_to_row(g, source='bundle_loo', view='BUNLOO-ISO+r', name=name))
    T = pd.DataFrame(rows)
    T['verdict'] = [verdict(r) for r in T.to_dict('records')]
    leaky = T.view.astype(str).isin(['ISO+', 'FEATADD-ISO+', 'RB-ISO+-keep0', 'RB-ISO+-keep1', 'RB-ISO+-keep2']) |         T.view.astype(str).str.startswith('ABL-vs-')
    T.loc[leaky, 'verdict'] = 'contaminada'
    # mx_seen cannot lose in the bench (fold-safe FPNet never saw the answer): judged by the class-1 simulation
    T.loc[T.name.astype(str).str.startswith('mx_seen'), 'verdict'] = 'artefacto'
    # ablation against base_iso measures the public extras (NP-likeness, frag_rescore), not a new signal
    T.loc[T.view.astype(str) == 'ABL-vs-base_iso', 'verdict'] = 'referencia'
    T.loc[leaky, 'verdict'] = 'contaminada'      # the ablation itself measured the leaky NP-likeness
    # K01 controls (library proximity, shuffled link): a pass here means confounding, not signal
    # F03 nulls and references (permuted/noise features, re-seeded base, position-only stage 2, retrained refs)
    ctl = T.name.astype(str).isin(['null', 'kn_ntan', 'kn_n5', 'ctl_only', 'perm0', 'perm1', 'perm2', 'noise',
                                   'seed23', 'none:rank', 'none:score', 'isor_s45_vs_cached', 'isor_s67_vs_cached',
                                   'ref_retrained_vs_full', 'stack_vs_full', 'null0_lam0.5_vs_none',
                                   'null1_lam0.5_vs_none', 'null2_lam0.5_vs_none'])
    T.loc[ctl, 'verdict'] = T.loc[ctl, 'verdict'].astype(str) + ' (control)'
    f = R / 'seen_gate' / 'seen_gate.csv'
    if f.exists():
        t = pd.read_csv(f)
        for (sim, gate), g in t.groupby(['sim', 'gate'], sort=False):
            row = long_to_row(g, source='seen_gate', view=f'SEEN-{sim}', name=f'mx_seen_{gate}')
            net = float(g.net.iloc[0])
            row['verdict'] = ('artefacto' if sim.startswith('reference') else
                              'PASA-sim' if net > 0.002 and row.get('PS2_lo', -1) > 0 else 'descartada-sim')
            row['net_LB'] = net
            T.loc[len(T)] = {**{k: None for k in T.columns}, **{k: v for k, v in row.items() if k in T.columns or k == 'net_LB'}}
    f = R / 'trans' / 'summary.csv'
    if f.exists():
        tr = pd.read_csv(f)
        for r in tr.to_dict('records'):
            T.loc[len(T)] = {**{k: None for k in T.columns}, 'source': 'trans', 'view': f"{r['scenario']}-{r['view']}",
                             'name': r['name'], 'PS2': r['delta'], 'PS2_lo': r['lo'], 'PS2_hi': r['hi'],
                             'PS2_rl': f"{r['rescues']}/{r['losses']}",
                             'verdict': ('PASA-P' if r['lo'] > 0 else 'parcial' if r['delta'] > 0 else 'nulo')}
    T.to_csv(R / 'criterion.csv', index=False)
    pd.set_option('display.width', 250); pd.set_option('display.max_rows', 400)
    cols = ['view', 'name', 'verdict', 'PS2', 'PS2_lo', 'PS1', 'F1S2', 'F1S2_lo', 'F2S2', 'F2S2_lo', 'F2S1', 'ALL', 'ALL_lo']
    show = T[T.verdict.isin(['PASA', 'PASA-P', 'PASA-sim'])][[c for c in cols if c in T.columns]]
    print(show.round(4).to_string(index=False))
    print(T.verdict.value_counts().to_string())


if __name__ == '__main__':
    main()
