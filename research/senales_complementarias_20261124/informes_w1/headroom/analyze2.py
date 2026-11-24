"""Follow-ups: (b) stratum, tail-rank distribution, isomer confusion, break-even precision, NP-example chemistry."""
import collections
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, RDConfig, RDLogger
from rdkit.Chem import rdMolDescriptors

RDLogger.DisableLog('rdApp.*')
OUT = Path(__file__).resolve().parent
ROOT = Path(r'C:/Kaggle/CASMI 2026')
M = pd.read_parquet(OUT / 'mols_enriched.parquet')
C = pd.read_parquet(OUT / 'cands.parquet')
N = len(M)
pd.set_option('display.width', 250)
pd.set_option('display.max_columns', 40)
pd.set_option('display.max_rows', 200)
res = {}


def show(title, obj):
    s = f'\n### {title}\n' + (obj.to_string(float_format=lambda x: f'{x:.3f}') if hasattr(obj, 'to_string') else json.dumps(obj, indent=1, default=str))
    print(s, flush=True)
    res[title] = json.loads(obj.reset_index().to_json(orient='records')) if hasattr(obj, 'reset_index') else obj


# ---- (b) structure in extlib with other spectra: what differs from the query?
ext = pd.read_parquet(ROOT / 'research' / 'external' / 'extlib_gnps_full' / 'ext_meta.parquet', columns=['inchikey14', 'adduct', 'ionization_mode', 'instrument_type', 'source_library', 'source_id'])
byk = {k: g for k, g in ext.groupby('inchikey14')}
rows = []
for r in M[M.ext3.str.startswith(('a', 'b'))].itertuples(index=False):
    g = byk.get(r.plain_key)
    if g is None:
        g = byk.get(r.key)
    q_add = set(r.adducts.split(';'))
    if g is None:
        rows.append(dict(ext3=r.ext3[0], matched=False))
        continue
    e_add = set(g.adduct.astype(str))
    rows.append(dict(ext3=r.ext3[0], matched=True, n_ref=len(g), same_adduct=bool(q_add & e_add), ref_adducts=';'.join(sorted(e_add))[:60],
                     ref_instr=';'.join(sorted(set(g.instrument_type.astype(str))))[:60], ref_lib=';'.join(sorted(set(g.source_library.astype(str))))[:80],
                     q_adducts=r.adducts, q_lib=r.usi_lib, absent=r.absent, top1=r.top1, cat=r.cat))
B = pd.DataFrame(rows)
show('(a)/(b) extlib structure: matched by plain key, same adduct in reference', B.groupby('ext3').agg(n=('matched', 'size'), matched=('matched', 'sum'), same_adduct=('same_adduct', 'mean'), absent=('absent', 'mean'), n_ref_med=('n_ref', 'median')))
bb = B[(B.ext3 == 'b') & B.matched]
show('(b) query library x outcome', bb.groupby('q_lib').agg(n=('absent', 'size'), absent=('absent', 'mean'), top1=('top1', 'mean'), same_adduct=('same_adduct', 'mean')).sort_values('n', ascending=False).head(12))
show('(b) reference libraries (top)', bb.ref_lib.value_counts().head(10).to_frame('n'))
show('(b) reference instruments (top)', bb.ref_instr.value_counts().head(10).to_frame('n'))
show('(b) catalogue of truth', bb.cat.value_counts().to_frame('n'))
show('(a) query library (top)', B[B.ext3 == 'a'].q_lib.value_counts().head(8).to_frame('n'))
Mb = M[M.ext3.str.startswith('b')]
show('(b) other descriptors', pd.DataFrame(dict(n=[len(Mb)], heavy_med=[Mb.heavy.median()], libmax_med=[Mb.library_max.median()], lfo=[Mb.leader_formula_ok.mean()],
                                                    tfl=[Mb.true_formula_in_list.mean()], pos_only=[(Mb.pol == 'pos only').mean()], tier_pop_med=[Mb.tier_pop.median()],
                                                    nspec_med=[Mb.n_spectra.median()], median_peaks=[Mb.median_peaks.median()], drug_db=[Mb.drug_db.mean()])))
Mc = M[M.ext3.str.startswith('c')]
show('(c) same descriptors', pd.DataFrame(dict(n=[len(Mc)], heavy_med=[Mc.heavy.median()], libmax_med=[Mc.library_max.median()], lfo=[Mc.leader_formula_ok.mean()],
                                                   tfl=[Mc.true_formula_in_list.mean()], pos_only=[(Mc.pol == 'pos only').mean()], tier_pop_med=[Mc.tier_pop.median()],
                                                   nspec_med=[Mc.n_spectra.median()], median_peaks=[Mc.median_peaks.median()], drug_db=[Mc.drug_db.mean()])))

# ---- tail rank distribution and isomer confusion
T = M[M['tl']]
dist = T['rank'].astype(int).value_counts().sort_index()
tailinfo = dict(n_tail=len(T), at2=int((T['rank'] == 2).sum()), at3_5=int(T['rank'].between(3, 5).sum()), at6_10=int(T['rank'].between(6, 10).sum()), at11_25=int((T['rank'] >= 11).sum()),
                mean_rr_tail=float(T.rr.mean()), leader_same_formula_as_truth=int(T.leader_formula_ok.sum()))
show('Tail-hit rank distribution (final lists)', tailinfo)
W = M[~M.top1]
iso = pd.DataFrame({'bucket': pd.cut(W.tan_leader, [-0.01, 0.2, 0.4, 0.6, 0.8, 1.0], labels=['<0.2', '0.2-0.4', '0.4-0.6', '0.6-0.8', '>=0.8']).astype(str),
                    'same_formula': W.leader_formula_ok, 'present': W.present, 'rr': W.rr})
show('Wrong leaders: Tanimoto(leader,truth) x same formula', iso.groupby(['bucket', 'same_formula']).agg(n=('rr', 'size'), answer_in_list=('present', 'mean'), mrr=('rr', 'mean')))

# ---- break-even precision for rank-2 insertion per stratum
be = {}
for name, mask in [('all', np.ones(N, bool)), ('NP pool', (M.np_status == 'natural_product').values), ('no NP annotation', (M.np_status != 'natural_product').values),
                   ('hard', M.hard.values), ('weak group', M.weak.values), ('tier group', (~M.weak).values), ('libmax>=0.825', (M.library_max >= 0.825).values),
                   ('(b) struct in extlib', M.ext3.str.startswith('b').values), ('heavy>=25', (M.heavy >= 25).values)]:
    d = M[mask]
    n = len(d)
    rk = d['rank'].values
    n_abs = int(np.isnan(rk).sum())
    cost_total = sum((1 / x - 1 / (x + 1)) if x < 25 else 1 / 25 for x in rk if not np.isnan(x) and x >= 2)
    cpl = cost_total / n
    be[name] = dict(n=n, absent=n_abs, absent_share=n_abs / n, shift_cost_per_list=cpl, breakeven_precision_per_inserted_list=2 * cpl,
                    breakeven_hit_rate_among_absent=(cpl / (0.5 * n_abs / n)) if n_abs else np.nan, max_gain_within=0.5 * n_abs / n, max_gain_panel=0.5 * n_abs / N)
show('Rank-2 insertion economics (insert in every list of the stratum)', pd.DataFrame(be).T)

# ---- LB translation of tail statistics
mean_rr_tail = float(T.rr.mean())
tr = dict(R10b_mean_rr_of_tail_hits=mean_rr_tail, LB_tail_mrr=0.490 - 0.456, LB_top1=0.456,
          LB_tail_share_est=(0.490 - 0.456) / mean_rr_tail, LB_absent_share_est=1 - 0.456 - (0.490 - 0.456) / mean_rr_tail,
          R10b_shares=dict(top1=float(M.top1.mean()), tail=float(M['tl'].mean()), absent=float(M.absent.mean())))
show('LB composition implied by R10b tail RR (interpretation)', tr)

# ---- NP examples (organizer, timsTOF) chemistry vs R10b
sys.path.insert(0, str(OUT))
import prep_classify as PC  # noqa: E402
pf = pq.ParquetFile(ROOT / 'data' / 'train.parquet')
parts = []
for i in range(pf.metadata.num_row_groups):
    t = pf.read_row_group(i, columns=['ingest_lib', 'normalized_smiles', 'inchikey14', 'adduct', 'instrument_type', 'collision_energy_orig'], use_threads=False).to_pandas()
    t = t[t.ingest_lib.astype(str).str.contains('np', case=False)]
    if len(t):
        parts.append(t)
npx = pd.concat(parts, ignore_index=True)
print('np-like ingest libs', npx.ingest_lib.value_counts().to_dict(), flush=True)
ex = npx[npx.ingest_lib == 'enveda-np-examples'] if (npx.ingest_lib == 'enveda-np-examples').any() else npx[npx.ingest_lib.str.contains('example', case=False)]
g = ex.groupby('inchikey14')
mol = g.normalized_smiles.first()
spec_per = g.size()
nprow = []
for k, s in mol.items():
    m = Chem.MolFromSmiles(s)
    if m is None:
        continue
    cls, flags = PC.classify(m)
    nprow.append(dict(key=k, heavy=m.GetNumHeavyAtoms(), chem_class=cls, glycoside=bool(flags.get('glycoside')), np_score=PC.npscore(m), n_spectra=int(spec_per[k])))
E = pd.DataFrame(nprow)
cmp = pd.DataFrame({'NP examples (organizer, n=%d)' % len(E): E.chem_class.value_counts(normalize=True),
                    'R10b all (n=1312)': M.chem_class.value_counts(normalize=True),
                    'R10b NP pool (n=222)': M[M.np_status == 'natural_product'].chem_class.value_counts(normalize=True)}).fillna(0)
show('Chemistry class shares: organizer NP examples vs R10b', cmp)
size = pd.DataFrame({'NP examples': E.heavy.describe(percentiles=[0.25, 0.5, 0.75, 0.9]), 'R10b all': M.heavy.describe(percentiles=[0.25, 0.5, 0.75, 0.9])})
show('Heavy atoms: NP examples vs R10b', size)
show('Other: glycoside share, NP-score median, spectra per molecule', pd.DataFrame({
    'NP examples': [E.glycoside.mean(), E.np_score.median(), E.n_spectra.median(), ex.adduct.astype(str).value_counts(normalize=True).head(4).round(3).to_dict(), ex.instrument_type.astype(str).value_counts(normalize=True).head(3).round(3).to_dict()],
    'R10b all': [M.glycoside.mean(), M.np_score.median(), M.n_spectra.median(), None, None]}, index=['glycoside', 'np_score_med', 'spectra_per_mol_med', 'adducts', 'instruments']))

(OUT / 'analysis2.json').write_text(json.dumps(res, indent=1, default=str), encoding='utf-8')
