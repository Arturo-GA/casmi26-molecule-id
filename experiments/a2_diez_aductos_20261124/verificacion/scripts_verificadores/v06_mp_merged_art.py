"""(c) mass prior, (e) merged items, (f) frag2 artifact: re-checks from molecules.csv / molecules_e180.csv.gz (read-only)."""
import sys
sys.path.insert(0, 'C:/Users/Arturo/AppData/Local/Temp/claude/eb800354dc7f5661/bdeb9e28-9b75-4666-9d53-2a188cb062a0/scratchpad/a2_verify')
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors
from stats_util import wil
RDLogger.DisableLog('rdApp.*')
ROOT = 'C:/Kaggle/CASMI 2026'
R = ROOT + '/experiments/a2_diez_aductos_20261124/runs/20261124T221306Z_oculto_np'
m = pd.read_csv(R + '/molecules.csv')
e = pd.read_csv(R + '/molecules_e180.csv.gz')
FREE, FULL, W, LEAD = 3.0, 8.0, 0.15, 5.0


def pen(ppm, c):
    d = np.abs(ppm - c)
    return np.where(d <= FREE, 0.0, -W * np.minimum(1.0, (d - FREE) / (FULL - FREE)))


print('=== (c) mass prior')
for conv in ('train', 'hidden'):
    x = m[(m.conv == conv) & m.MP_has_prior]
    p = pen(x.MP_ppm.to_numpy(), -1.5)
    print(f' NP {conv}: penalised {int((p < 0).sum())}, check vs csv {int((x.MP_penalty < 0).sum())}; '
          f'penalty magnitudes of penalised: median {np.median(-p[p < 0]):.4f}, max {(-p).max():.4f}, '
          f'n with |pen| >= 0.03 (>= 1 rank-gap at ranks 3-4): {int((p <= -0.03).sum())}, >= 0.06: {int((p <= -0.06).sum())}')
    side_hi = int((x.MP_ppm > -1.5 + FREE).sum()); side_lo = int((x.MP_ppm < -1.5 - FREE).sum())
    print(f'   side: ppm > +1.5 (truth heavier than nm): {side_hi}; ppm < -4.5: {side_lo}; '
          f'rank-1 vulnerable {int(x.MP_rank1_vulnerable.sum())} -> polarity {x[x.MP_rank1_vulnerable].polarity.value_counts().to_dict()}, '
          f'M {sorted(x[x.MP_rank1_vulnerable].M.round(1).tolist())}')
    print('   penalised by polarity', x[p < 0].polarity.value_counts().to_dict(), ' panel polarity', x.polarity.value_counts().to_dict())
xh = m[(m.conv == 'hidden') & m.MP_has_prior].copy()
eh = e[(e.conv == 'hidden') & e.MP_has_prior].copy()
et = e[(e.conv == 'train') & e.MP_has_prior].copy()
print(' centre scan (penalised / rank1-vulnerable / sum of penalty magnitudes):')
for c in (-2.0, -1.5, -1.0, -0.75, -0.5, -0.25, 0.0, 0.25, 0.5):
    pn = pen(xh.MP_ppm.to_numpy(), c); pe = pen(eh.MP_ppm.to_numpy(), c)
    vn = int((np.abs(xh.MP_ppm - c) > LEAD).sum()); ve = int((np.abs(eh.MP_ppm - c) > LEAD).sum())
    print(f'   c={c:+.2f}  NP hidden {int((pn < 0).sum()):3d} / {vn} / {-pn.sum():.3f}   E180 hidden {int((pe < 0).sum()):4d} / {ve:3d} / {-pe.sum():.2f}')
# paired change NP hidden: -1.5 vs 0 and -0.25
for c in (-0.25, 0.0):
    a = pen(xh.MP_ppm.to_numpy(), -1.5) < 0; b = pen(xh.MP_ppm.to_numpy(), c) < 0
    print(f' paired NP hidden -1.5 vs {c}: both {int((a & b).sum())}, only at -1.5 {int((a & ~b).sum())}, only at {c} {int((~a & b).sum())}')
# bootstrap CI of the difference in penalised counts (NP hidden), and of the optimum centre
rng = np.random.default_rng(0)
ppm = xh.MP_ppm.to_numpy()
diffs, best = [], []
grid = np.round(np.arange(-2.0, 1.01, 0.25), 2)
for _ in range(5000):
    s = ppm[rng.integers(0, len(ppm), len(ppm))]
    diffs.append(int((pen(s, -1.5) < 0).sum()) - int((pen(s, 0.0) < 0).sum()))
    cnt = [int((pen(s, c) < 0).sum()) for c in grid]
    best.append(grid[int(np.argmin(cnt))])
print(f' bootstrap (5000) penalised(-1.5) - penalised(0): mean {np.mean(diffs):.2f}, 95% [{np.percentile(diffs, 2.5):.0f}, {np.percentile(diffs, 97.5):.0f}]')
print(f' bootstrap argmin centre: median {np.median(best)}, 95% [{np.percentile(best, 2.5)}, {np.percentile(best, 97.5)}]')
print(' median MP ppm by polarity (hidden) NP', xh.groupby('polarity').MP_ppm.median().round(3).to_dict(),
      ' E180', eh.groupby('polarity').MP_ppm.median().round(3).to_dict())
print(' median MP ppm by polarity (train) E180', et.groupby('polarity').MP_ppm.median().round(3).to_dict())
# mass dependence of the convention shift: hidden - train MP ppm for pos-only molecules
xt = m[(m.conv == 'train') & m.MP_has_prior].set_index('inchikey14')
xh2 = xh.set_index('inchikey14')
sh = (xh2.MP_ppm - xt.MP_ppm.reindex(xh2.index))
print(' shift hidden-train MP ppm, pos-only: median', round(float(sh[xh2.polarity == 'pos'].median()), 3),
      'range', round(float(sh[xh2.polarity == 'pos'].min()), 3), round(float(sh[xh2.polarity == 'pos'].max()), 3))

print('\n=== (e) merged items')
for nm, d in (('NP', m[m.conv == 'hidden']), ('E180', e[e.conv == 'hidden'])):
    tab = d.groupby('polarity').agg(n=('E2_MERGED_inconsistent', 'size'), e2=('E2_MERGED_inconsistent', 'sum'),
                                    pp=('MERGED_inconsistent', 'sum'))
    print(f' {nm}:'); print(tab.to_string())
    print(f'  E2 inconsistent {wil(int(d.E2_MERGED_inconsistent.sum()), len(d))}; per-polarity {wil(int(d.MERGED_inconsistent.sum()), len(d))}')
    print(f'  E2 inconsistent among single-adduct molecules: {int(d[d.n_adducts == 1].E2_MERGED_inconsistent.sum())} of {int((d.n_adducts == 1).sum())}')
# indirect standardisation: E2 rate by polarity class in E180 applied to NP polarity mix
d0 = m[m.conv == 'hidden']; e0 = e[e.conv == 'hidden']
r = e0.groupby('polarity').E2_MERGED_inconsistent.mean()
exp = float((d0.polarity.map(r)).sum())
print(f' expected NP E2-inconsistent from E180 rates by polarity class: {exp:.1f} (observed {int(d0.E2_MERGED_inconsistent.sum())})')
r2 = e0.assign(k=e0.polarity + '_' + e0.n_adducts.clip(upper=4).astype(str)).groupby('k').E2_MERGED_inconsistent.mean()
k0 = d0.polarity + '_' + d0.n_adducts.clip(upper=4).astype(str)
print(f' expected NP E2-inconsistent from E180 rates by polarity x n_adducts: {float(k0.map(r2).fillna(r.mean()).sum()):.1f}; '
      f'cells missing in E180: {sorted(set(k0) - set(r2.index))}')
# visible test polarity mix
te = pd.read_parquet(ROOT + '/data/test.parquet', columns=['molecule_id', 'ionization_mode', 'adduct'])
pol = te.groupby('molecule_id').ionization_mode.agg(lambda s: 'pos' if (s == 'positive').all() else 'neg' if (s == 'negative').all() else 'mixed')
print(' visible test molecules', te.molecule_id.nunique(), 'polarity', pol.value_counts().to_dict(), 'adducts', te.adduct.value_counts().to_dict())

print('\n=== (f) frag2 artifact')
npx = pq.read_table(ROOT + '/data/train.parquet', columns=['ingest_lib', 'inchikey14', 'normalized_smiles'],
                    filters=[('ingest_lib', '=', 'enveda-np-examples')]).to_pandas().drop_duplicates('inchikey14').set_index('inchikey14')
form = {k: rdMolDescriptors.CalcMolFormula(Chem.MolFromSmiles(s)) for k, s in npx.normalized_smiles.items()}


def count(f, el):
    import re
    mm = re.search(rf'{el}(\d*)(?![a-z])', f)
    return 0 if mm is None else int(mm.group(1) or 1)


h = m[m.conv == 'hidden'].set_index('inchikey14')
nh4 = h[(h.ART_NH4_spectra > 0) & h.ART_NH4_partner_peak & ~h.ART_NH4_truth_has_nh2]
fa = h[(h.ART_FA_spectra > 0) & h.ART_FA_partner_peak & ~h.ART_FA_truth_has_cooh]
nN = pd.Series({k: count(form[k], 'N') for k in nh4.index})
nO = pd.Series({k: count(form[k], 'O') for k in fa.index})
print(f' NH4 artifact molecules (truth lacks NH2): {len(nh4)}; truth formula has no N: {int((nN == 0).sum())}; has N: {int((nN > 0).sum())}')
print(f'   NH4 molecules with ONLY NH4 spectra: {int((nh4.adducts == "[M+NH4]+").sum())}; their other adducts: '
      f'{nh4.adducts.value_counts().head(8).to_dict()}')
print(f' FA artifact molecules (truth lacks COOH): {len(fa)}; truth O count >= 2: {int((nO >= 2).sum())}; '
      f'FA-only: {int((fa.adducts == "[M+CH2O2-H]-").sum())}')
print('   FA artifact molecules by adduct set', fa.adducts.value_counts().head(8).to_dict())
