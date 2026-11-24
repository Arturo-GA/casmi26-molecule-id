"""Read-only. (1) inconsistent FPNet merged item rate when NP-example molecules are subsampled to the visible-test
spectra-per-molecule distribution (hidden median is 3); (2) mass-rule exposure for alternative centres (hidden-like)."""
import sys, json
import numpy as np, pandas as pd, pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors
RDLogger.DisableLog('rdApp.*')
ROOT, OUT = sys.argv[1], sys.argv[2]
tr = pq.read_table(f'{ROOT}/data/train.parquet', columns=['ingest_lib', 'inchikey14', 'normalized_smiles', 'adduct', 'ionization_mode', 'precursor_mz'],
                   filters=[('ingest_lib', '=', 'enveda-np-examples')]).to_pandas()
te = pd.read_parquet(f'{ROOT}/data/test.parquet', columns=['molecule_id'])
kdist = te.groupby('molecule_id').size().values
rng = np.random.default_rng(0)
groups = [g for _, g in tr.groupby('inchikey14')]
def bad_item(g):
    for _, gg in g.groupby('ionization_mode'):
        ads = list(gg.adduct); pr = gg.precursor_mz.values
        lab = max(ads, key=ads.count)
        if abs(np.median(pr) - np.median(pr[np.array(ads) == lab])) > 0.5:
            return True
    return False
rates = []
for rep in range(200):
    n_bad = 0
    for g in groups:
        k = int(rng.choice(kdist))
        sub = g.sample(min(k, len(g)), random_state=int(rng.integers(1e9)))
        n_bad += bad_item(sub)
    rates.append(n_bad / len(groups))
res = dict(subsampled_rate_mean=round(float(np.mean(rates)), 3), subsampled_rate_p5=round(float(np.percentile(rates, 5)), 3),
           subsampled_rate_p95=round(float(np.percentile(rates, 95)), 3), full_rate=round(float(np.mean([bad_item(g) for g in groups])), 3))
# (2) mass centres, hidden-like (positive m/z minus 0.000548), cell-23 convention ppm = (M - nm)/nm*1e6, molecule median nm
ADD = {'[M+H]+': 1.007276, '[M-H]-': -1.007276, '[M+Na]+': 22.989218, '[M+NH4]+': 18.033823, '[M+K]+': 38.963158,
       '[M+CH2O2-H]-': 44.998201, '[M+Cl]-': 34.969402}
mass = {s: Descriptors.ExactMolWt(Chem.MolFromSmiles(s)) for s in tr.normalized_smiles.unique()}
d = tr.copy(); d['M'] = d.normalized_smiles.map(mass)
d['nm'] = d.precursor_mz - np.where(d.ionization_mode == 'positive', 0.000548, 0.0) - d.adduct.map(ADD)
d = d[np.isfinite(d.nm)]
per = d.groupby('inchikey14').agg(nm=('nm', 'median'), M=('M', 'first'), allpos=('ionization_mode', lambda x: bool((x == 'positive').all())))
per['ppm'] = (per.M - per.nm) / per.nm * 1e6
out = {}
for c in (-1.5, -0.8, -0.4, 0.0):
    for free, lead in ((3.0, 5.0), (2.5, 4.0)):
        dd = np.abs(per.ppm - c)
        out[f'centre{c}_free{free}_lead{lead}'] = dict(penalised_all=round(float((dd > free).mean()), 3), rank1_rule_all=round(float((dd > lead).mean()), 3),
                                                      penalised_allpos=round(float((dd[per.allpos] > free).mean()), 3),
                                                      rank1_rule_allpos=round(float((dd[per.allpos] > lead).mean()), 3))
res['mass_centres_hidden_like'] = out
res['hidden_like_molecule_ppm_quantiles'] = {str(q): round(float(per.ppm.quantile(q)), 2) for q in (0.01, 0.025, 0.05, 0.5, 0.95, 0.975, 0.99)}
json.dump(res, open(OUT, 'w'), indent=1)
print(json.dumps(res, indent=1))
