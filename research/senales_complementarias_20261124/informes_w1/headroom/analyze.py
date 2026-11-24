"""Headroom analysis on R10b final 0.501 lists (read-only inputs; outputs in scratch)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
M = pd.read_parquet(OUT / 'mols.parquet')
C = pd.read_parquet(OUT / 'cands.parquet')
T = pd.read_parquet(OUT / 'tier_info.parquet').set_index('key')
N = len(M)
RNG = np.random.default_rng(7)
pd.set_option('display.width', 250)
pd.set_option('display.max_columns', 40)
pd.set_option('display.max_rows', 400)


def tier_lookup(k1, k2):
    for k in (k1, k2):
        if isinstance(k, str) and k in T.index:
            r = T.loc[k]
            return float(r.tier_pop), int(r.tier_src), True
    return np.nan, 0, False


tp = [tier_lookup(a, b) for a, b in zip(M.key, M.plain_key)]
M['tier_pop'] = [x[0] for x in tp]
M['tier_src'] = [x[1] for x in tp]
M['in_tier'] = [x[2] for x in tp]
cp = [tier_lookup(a, b) for a, b in zip(C.plain_key, C.metric_key)]
C['tier_pop'] = [x[0] for x in cp]
C['tier_src'] = [x[1] for x in cp]
C['in_tier'] = [x[2] for x in cp]

# derived strata
M['present'] = M['rank'].notna()
M['top1'] = M['rank'] == 1
M['tl'] = M.present & (M['rank'] > 1)
M['absent'] = ~M.present
M['ext3'] = np.where(M.extlib_exact_spectrum, 'a exact query spectrum in extlib', np.where(M.extlib_struct, 'b structure in extlib, other spectra', 'c not in extlib'))
M['np_any'] = M.pool_np | M.in_lotus_table | ((M.tier_src & 4) > 0)
M['drug_db'] = (M.tier_src & 32) > 0
M['np3'] = np.where(M.np_status == 'natural_product', 'NP (COCONUT/LOTUS pool)', np.where(M.np_any, 'NP-annotated elsewhere (LOTUS/PubChem NP depositor)', 'no NP annotation'))
M['libmax_bin'] = pd.cut(M.library_max, [-0.01, 0.3, 0.5, 0.7, 0.825, 1.01], labels=['<0.30', '0.30-0.50', '0.50-0.70', '0.70-0.825', '>=0.825']).astype(str)
M['heavy_bin'] = pd.cut(M.heavy, [0, 14, 19, 24, 29, 39, 200], labels=['<15', '15-19', '20-24', '25-29', '30-39', '>=40']).astype(str)
M['pol'] = M.modes.map(lambda s: 'pos only' if s == 'positive' else 'neg only' if s == 'negative' else 'pos+neg')
M['adduct_grp'] = M.adducts.map(lambda s: '[M+H]+ only' if s == '[M+H]+' else '[M-H]- only' if s == '[M-H]-' else 'has [M+Na]+' if '[M+Na]+' in s else 'has [M+NH4]+' if '[M+NH4]+' in s else 'mixed H+/H-')
M['instr'] = M.instruments.map(lambda s: 'Orbitrap only' if s == 'Orbitrap' else 'any TOF')
M['nspec'] = M.n_spectra.map(lambda n: '1' if n == 1 else '2' if n == 2 else '>=3')
M['lfo'] = np.where(M.leader_formula_ok, 'leader formula = true', 'leader formula wrong')
M['tfl'] = np.where(M.true_formula_in_list, 'true formula in list', 'true formula NOT in list')
M['cat'] = np.where(M.in_pool, 'in pool (train+COCONUT)', np.where(M.in_tier, 'PubChem tier only', 'in neither'))
M['popb'] = pd.cut(M[['tier_pop', 'pop']].max(axis=1).fillna(-1), [-2, -0.5, 3, 5, 8, 100], labels=['no doc', '<3', '3-5', '5-8', '>=8']).astype(str)
M['nps_bin'] = pd.cut(M.np_score, [-10, -1, 0, 1, 10], labels=['<-1', '-1..0', '0..1', '>=1']).astype(str)
M['apex_changed'] = np.where(M.leader_changed_by_apex, 'APEX changed leader', 'APEX kept leader')
lm = M.library_max
M['weak'] = (~(lm >= 0.825)) & (~M.leader_changed_by_apex) & (M.pol == 'pos only')
M['weak_s'] = np.where(M.weak, 'weak group (0.509 tier leaves alone)', 'tier group')
M['hard'] = (M.ext3 == 'c not in extlib') & (lm < 0.825)
M['hardnp'] = M.hard & (M.np3 != 'no NP annotation')
M['lib_top'] = M.usi_lib.map(lambda s: s if s in ('REFRAME-POSITIVE-LIBRARY', 'MULTIPLEX-SYNTHESIS-LIBRARY-ALL-PARTITION-1') else 'other GNPS libs')


def summ(df):
    n = len(df)
    tailrr = df.loc[df['tl'], 'rr']
    return pd.Series(dict(n=n, MRR=df.rr.mean(), top1=df.top1.mean(), tail=df['tl'].mean(), absent=df.absent.mean(),
                          tail_mrr=(df.rr * df['tl']).mean(), mean_rr_tail=tailrr.mean() if len(tailrr) else np.nan,
                          panel_loss=(1 - df.rr).sum() / N))


def table(col, order=None):
    t = M.groupby(col).apply(summ)
    if order:
        t = t.reindex([o for o in order if o in t.index])
    t['n'] = t['n'].astype(int)
    return t


out = {}
lines = []


def show(title, t):
    s = f'\n### {title}\n' + t.to_string(float_format=lambda x: f'{x:.3f}')
    print(s)
    lines.append(s)
    out[title] = json.loads(t.reset_index().to_json(orient='records'))


# ---- stage MRRs
stage_cols = ['rank_pre_n035net', 'rank_pre_apex', 'rank_pre_aprior', 'rank_pre_npx', 'rank_pre_e180x', 'rank']
st = {}
for grp_name, mask in [('all', np.ones(N, bool)), ('NP pool', M.np_status == 'natural_product'), ('unknown', M.np_status != 'natural_product'),
                       ('exact spectrum in extlib', M.ext3.str.startswith('a')), ('struct in extlib only', M.ext3.str.startswith('b')), ('not in extlib', M.ext3.str.startswith('c'))]:
    row = {}
    for c in stage_cols:
        r = M.loc[mask, c]
        row[c] = float(np.mean([0 if pd.isna(x) else 1 / x for x in r]))
        row[c + '_top1'] = float((r == 1).mean())
    row['n'] = int(mask.sum())
    st[grp_name] = row
stt = pd.DataFrame(st).T[['n'] + [c for c in stage_cols] + [c + '_top1' for c in stage_cols]]
show('Stage MRR (pipeline order: pre_n035net -> pre_apex_extlib -> [APEX extlib + P5 tail + FR] -> pre_aprior -> pre_npx -> pre_e180x -> final)', stt)

show('All', summ(M).to_frame('all').T)
for col, order in [('ext3', None), ('np3', None), ('np_status', None), ('cohort', None), ('libmax_bin', ['<0.30', '0.30-0.50', '0.50-0.70', '0.70-0.825', '>=0.825']),
                   ('apex_changed', None), ('weak_s', None), ('heavy_bin', ['<15', '15-19', '20-24', '25-29', '30-39', '>=40']), ('lfo', None), ('tfl', None),
                   ('pol', None), ('adduct_grp', None), ('instr', None), ('nspec', None), ('cat', None), ('popb', ['no doc', '<3', '3-5', '5-8', '>=8']),
                   ('nps_bin', ['<-1', '-1..0', '0..1', '>=1']), ('chem_class', None), ('glycoside', None), ('lib_top', None), ('split', None)]:
    show(f'By {col}', table(col, order))

# cross: extlib x np3, and hard strata
show('By ext3 x np3', M.groupby(['ext3', 'np3']).apply(summ))
show('Hard stratum (not in extlib & library_max<0.825) by np3', M[M.hard].groupby('np3').apply(summ))
show('Hard stratum by heavy_bin', M[M.hard].groupby('heavy_bin').apply(summ))
show('Hard stratum by chem_class', M[M.hard].groupby('chem_class').apply(summ))
show('Hard stratum by pol', M[M.hard].groupby('pol').apply(summ))
show('Hard stratum by lfo', M[M.hard].groupby('lfo').apply(summ))
show('Hard stratum by cat', M[M.hard].groupby('cat').apply(summ))
show('NP-annotated (any) by ext3', M[M.np3 != 'no NP annotation'].groupby('ext3').apply(summ))
show('NP-annotated (any) by chem_class', M[M.np3 != 'no NP annotation'].groupby('chem_class').apply(summ))
show('NP-annotated (any) by heavy_bin', M[M.np3 != 'no NP annotation'].groupby('heavy_bin').apply(summ))

# ---- absent answers profile
A = M[M.absent]
prof = {}
prof['n_absent'] = len(A)
for col in ['cat', 'ext3', 'np3', 'chem_class', 'lfo', 'tfl', 'heavy_bin', 'pol', 'libmax_bin', 'weak_s', 'popb', 'glycoside']:
    prof[col] = A[col].value_counts().to_dict()
prof['absent_but_present_earlier'] = {c: int(A[c].notna().sum()) for c in stage_cols[:-1]}
prof['absent_earlier_rank_hist_pre_apex'] = A.rank_pre_apex.dropna().astype(int).value_counts().sort_index().to_dict()
prof['max_tan_nontruth_quantiles'] = A.max_tan_nontruth.quantile([0.1, 0.25, 0.5, 0.75, 0.9]).round(3).to_dict()
prof['max_tan>=0.7'] = int((A.max_tan_nontruth >= 0.7).sum())
prof['max_tan>=0.5'] = int((A.max_tan_nontruth >= 0.5).sum())
prof['best_analog_fdelta_top'] = A.best_analog_fdelta.value_counts().head(15).to_dict()
prof['leader_fdelta_top'] = A.leader_fdelta.value_counts().head(10).to_dict()
# documentation of absent truth vs list
lmaxpop = C.groupby('molecule_id').tier_pop.max()
leadpop = C[C.pos == 1].set_index('molecule_id').tier_pop
A2 = A.assign(list_max_pop=A.molecule_id.map(lmaxpop), leader_pop=A.molecule_id.map(leadpop))
prof['truth_pop_gt_leader_pop'] = int((A2.tier_pop > A2.leader_pop).sum())
prof['truth_pop_gt_list_max_pop'] = int((A2.tier_pop > A2.list_max_pop).sum())
prof['truth_in_tier'] = int(A2.in_tier.sum())
prof['truth_pop_quantiles(absent, in tier)'] = A2.loc[A2.in_tier, 'tier_pop'].quantile([0.25, 0.5, 0.75]).round(2).to_dict()
prof['truth_pop_quantiles(top1)'] = M.loc[M.top1 & M.in_tier, 'tier_pop'].quantile([0.25, 0.5, 0.75]).round(2).to_dict()
prof['leader_pop_quantiles(absent)'] = A2.leader_pop.quantile([0.25, 0.5, 0.75]).round(2).to_dict()
print('\n### Absent-answer profile\n' + json.dumps(prof, indent=1, default=str))
out['absent_profile'] = prof

# wrong leaders: near-miss structure
W = M[~M.top1]
wl = dict(n=len(W), tan_leader_q=W.tan_leader.quantile([0.25, 0.5, 0.75]).round(3).to_dict(),
          same_formula_leader=int(W.leader_formula_ok.sum()),
          same_formula_and_tan_ge_0p6=int((W.leader_formula_ok & (W.tan_leader >= 0.6)).sum()),
          leader_class_eq_truth_class=int((W.leader_class == W.chem_class).sum()))
print('\n### Wrong-leader profile\n' + json.dumps(wl, indent=1))
out['wrong_leader_profile'] = wl


# ---- levers
def lever_table(mask_name, mask):
    d = M[mask]
    r = {}
    n = len(d)
    rr = d.rr.values
    rk = d['rank'].values
    r['n'] = n
    r['MRR'] = rr.mean()
    # L1 perfect leader for present answers
    r['L1_perfect_leader'] = np.nansum([(1 - 1 / x) for x in rk if not np.isnan(x)]) / N
    # L2 promote ranks>=3 to 2 (no leader change); and 3-5 only
    r['L2_tail_to_2(all)'] = np.nansum([(0.5 - 1 / x) for x in rk if not np.isnan(x) and x >= 3]) / N
    r['L2_ranks3-5_to_2'] = np.nansum([(0.5 - 1 / x) for x in rk if not np.isnan(x) and 3 <= x <= 5]) / N
    # L4 insertion of absent answers at rank 2 with p=1 (max) ; shift cost if every list in the stratum gets one insertion
    n_abs = int(np.isnan(rk).sum())
    r['n_absent'] = n_abs
    r['L4_insert@2_max(p=1)'] = 0.5 * n_abs / N
    r['L4_insert@1_max(p=1)'] = 1.0 * n_abs / N
    cost = sum((1 / x - 1 / (x + 1)) if x < 25 else 1 / 25 for x in rk if not np.isnan(x) and x >= 2) / N
    r['L4_shift_cost_if_all_lists'] = cost
    r['L4_breakeven_precision(per inserted list)'] = (cost / n) / (0.5 * n_abs / n) * 1.0 if n_abs else np.nan
    return r


lev = {}
for name, mask in [('all', np.ones(N, bool)), ('NP pool', (M.np_status == 'natural_product').values), ('unknown', (M.np_status != 'natural_product').values),
                   ('not in extlib', M.ext3.str.startswith('c').values), ('hard (no extlib, libmax<0.825)', M.hard.values),
                   ('hard & NP-annotated', M.hardnp.values), ('weak group', M.weak.values), ('tier group', (~M.weak).values),
                   ('heavy>=25', (M.heavy >= 25).values), ('leader formula wrong', (~M.leader_formula_ok).values)]:
    lev[name] = lever_table(name, mask)
levt = pd.DataFrame(lev).T
show('Levers (panel-level MRR units, /1312)', levt)

# L3 formula oracle: stable partition true-formula candidates first
cf = C.merge(M[['molecule_id', 'formula', 'key']].rename(columns={'formula': 'tform', 'key': 'tkey'}), on='molecule_id')
cf['ok'] = cf.formula == cf.tform
new_rr = {}
for m, g in cf.groupby('molecule_id', sort=False):
    g = g.sort_values('pos')
    order = pd.concat([g[g.ok], g[~g.ok]])
    hit = np.flatnonzero(order.metric_key.values == order.tkey.values)
    new_rr[m] = 0.0 if len(hit) == 0 else 1 / (hit[0] + 1)
M['rr_formula_oracle'] = M.molecule_id.map(new_rr).fillna(0)
fo = {}
for name, mask in [('all', np.ones(N, bool)), ('NP pool', (M.np_status == 'natural_product').values), ('hard', M.hard.values), ('weak group', M.weak.values),
                   ('leader formula wrong', (~M.leader_formula_ok).values)]:
    d = M[mask]
    fo[name] = dict(n=len(d), MRR=d.rr.mean(), MRR_formula_oracle=d.rr_formula_oracle.mean(), delta_within=d.rr_formula_oracle.mean() - d.rr.mean(),
                    panel_delta=(d.rr_formula_oracle - d.rr).sum() / N, top1_after=(d.rr_formula_oracle == 1).mean(), top1_before=d.top1.mean())
show('L3 formula oracle (true-formula candidates moved first, order kept)', pd.DataFrame(fo).T)

# L5 retrieval: absent answers in PubChem tier ranked like present answers of same stratum
l5 = {}
for name, mask in [('all', np.ones(N, bool)), ('hard', M.hard.values), ('NP-annotated', (M.np3 != 'no NP annotation').values)]:
    d = M[mask]
    cond = d.loc[d.present, 'rr'].mean()
    na_tier = int((d.absent & d.in_tier).sum())
    na_none = int((d.absent & ~d.in_tier & ~d.in_pool).sum())
    l5[name] = dict(n=len(d), absent=int(d.absent.sum()), absent_in_tier=na_tier, absent_in_pool=int((d.absent & d.in_pool).sum()), absent_in_neither=na_none,
                    cond_rr_present=cond, L5_gain_if_retrieved_like_present=na_tier * cond / N)
show('L5 retrieval ceiling (absent answers that are in PubChem tier, ranked like present answers)', pd.DataFrame(l5).T)

# layer damage/gain counts by stratum
lay = {}
for a, b, nm in [('rank_pre_apex', 'rank_pre_aprior', 'APEX+P5+FR'), ('rank_pre_npx', 'rank_pre_e180x', 'NPX'), ('rank_pre_e180x', 'rank', 'E180X'), ('rank_pre_aprior', 'rank_pre_npx', 'APRIOR+UNIQ')]:
    for grp, mask in [('all', np.ones(N, bool)), ('NP pool', (M.np_status == 'natural_product').values), ('no NP annotation', (M.np3 == 'no NP annotation').values)]:
        d = M[mask]
        ra = d[a].map(lambda x: 0 if pd.isna(x) else 1 / x)
        rb = d[b].map(lambda x: 0 if pd.isna(x) else 1 / x)
        lay[f'{nm} | {grp}'] = dict(n=len(d), delta_within=(rb - ra).mean(), up=int((rb > ra).sum()), down=int((rb < ra).sum()),
                                    top1_gained=int(((d[b] == 1) & (d[a] != 1)).sum()), top1_lost=int(((d[a] == 1) & (d[b] != 1)).sum()))
show('Layer effects on R10b', pd.DataFrame(lay).T)

# NP chemistry: absent vs hit within NP-annotated
NPm = M[M.np3 != 'no NP annotation']
chem = NPm.groupby(np.where(NPm.top1, 'top1', np.where(NPm['tl'], 'tail', 'absent'))).agg(
    n=('molecule_id', 'size'), heavy_med=('heavy', 'median'), mw_med=('mw', 'median'), rings_med=('rings', 'median'), fsp3_med=('fsp3', 'median'),
    stereo_med=('stereocenters', 'median'), nps_med=('np_score', 'median'), glyco=('glycoside', 'mean'), libmax_med=('library_max', 'median'),
    extlib_any=('extlib_struct', 'mean'), lfo=('leader_formula_ok', 'mean'))
show('NP-annotated chemistry by outcome', chem)
allchem = M.groupby(np.where(M.top1, 'top1', np.where(M['tl'], 'tail', 'absent'))).agg(
    n=('molecule_id', 'size'), heavy_med=('heavy', 'median'), mw_med=('mw', 'median'), rings_med=('rings', 'median'), fsp3_med=('fsp3', 'median'),
    stereo_med=('stereocenters', 'median'), nps_med=('np_score', 'median'), glyco=('glycoside', 'mean'), libmax_med=('library_max', 'median'),
    extlib_any=('extlib_struct', 'mean'), lfo=('leader_formula_ok', 'mean'))
show('All chemistry by outcome', allchem)
show('Heavy-atom distribution (quantiles) by np3', M.groupby('np3').heavy.describe(percentiles=[0.25, 0.5, 0.75, 0.9]))

# bootstrap CIs for headline strata MRR
def ci(x):
    x = np.asarray(x, float)
    b = x[RNG.integers(0, len(x), (4000, len(x)))].mean(1)
    return [round(float(np.quantile(b, 0.025)), 4), round(float(np.quantile(b, 0.975)), 4)]


cis = {nm: dict(n=int(mk.sum()), MRR=round(float(M.loc[mk, 'rr'].mean()), 4), ci=ci(M.loc[mk, 'rr']), absent=round(float(M.loc[mk, 'absent'].mean()), 3), absent_ci=ci(M.loc[mk, 'absent']))
       for nm, mk in [('all', np.ones(N, bool)), ('hard', M.hard.values), ('hard & NP', M.hardnp.values), ('not in extlib', M.ext3.str.startswith('c').values),
                      ('NP pool', (M.np_status == 'natural_product').values), ('heavy>=30', (M.heavy >= 30).values), ('weak group', M.weak.values)]}
print('\n### Bootstrap CIs\n' + json.dumps(cis, indent=1))
out['cis'] = cis

M.to_parquet(OUT / 'mols_enriched.parquet', index=False)
(OUT / 'analysis.json').write_text(json.dumps(out, indent=1, default=str), encoding='utf-8')
(OUT / 'analysis_tables.txt').write_text('\n'.join(lines), encoding='utf-8')
