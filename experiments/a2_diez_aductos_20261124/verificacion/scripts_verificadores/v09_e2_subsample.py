import numpy as np, pandas as pd, pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors
RDLogger.DisableLog('rdApp.*')
ROOT = 'C:/Kaggle/CASMI 2026'
E = 0.00054858
H, e, C, N, O = 1.00782503207, 0.00054857990, 12.0, 14.0030740048, 15.9949146196
NA, K, CL = 22.9897692809, 38.96370668, 34.96885268
P, H2O = H - e, 2 * H + O
D = {'[M+H]+': P, '[M+NH4]+': N + 4 * H - e, '[M+Na]+': NA - e, '[M+K]+': K - e, '[M-H2O+H]+': P - H2O, '[M-2H2O+H]+': P - 2 * H2O,
     '[M-H]-': -P, '[M-H2O-H]-': -P - H2O, '[M+CH2O2-H]-': C + 2 * H + 2 * O - P, '[M+Cl]-': CL + e}
df = pq.read_table(ROOT + '/data/train.parquet', columns=['ingest_lib', 'inchikey14', 'normalized_smiles', 'adduct', 'ionization_mode', 'precursor_mz'],
                   filters=[('ingest_lib', '=', 'enveda-np-examples')]).to_pandas()
Ms = {s: Descriptors.ExactMolWt(Chem.MolFromSmiles(s)) for s in df.normalized_smiles.unique()}
df['M'] = df.normalized_smiles.map(Ms)
df['pos'] = df.ionization_mode.eq('positive')
df['prec'] = df.precursor_mz.astype(float) - np.where(df.pos, E, 0.0)
groups = [g for _, g in df.groupby('inchikey14', sort=False)]
def e2_incons(g):
    lab = g.adduct.iloc[0]; prec = float(np.median(g.prec)); return abs(prec - D[lab] - g.M.iloc[0]) > 0.01
def mixed(g):
    return g.pos.any() and (~g.pos).any()
print('full NP: E2 inconsistent', sum(e2_incons(g) for g in groups), 'mixed polarity', sum(mixed(g) for g in groups))
sizes = pd.read_parquet(ROOT + '/data/test.parquet', columns=['molecule_id']).groupby('molecule_id').size().values
rng = np.random.default_rng(0)
acc, accm = [], []
for _ in range(200):
    c = cm = 0
    for g in groups:
        k = int(rng.choice(sizes))
        sub = g.sample(min(k, len(g)), random_state=int(rng.integers(1 << 31)))
        c += e2_incons(sub); cm += mixed(sub)
    acc.append(c / len(groups)); accm.append(cm / len(groups))
print(f'subsampled to visible-test spectra counts (200 reps): E2 inconsistent mean {np.mean(acc):.4f} [p5 {np.percentile(acc,5):.4f}, p95 {np.percentile(acc,95):.4f}]; '
      f'mixed-polarity share mean {np.mean(accm):.4f}')
# order sensitivity: E2 uses the FIRST row's adduct; how many full-NP verdicts flip under a random row order?
flips = []
for rep in range(200):
    f = 0
    for g in groups:
        f += e2_incons(g.sample(frac=1.0, random_state=int(rng.integers(1 << 31))))
    flips.append(f)
print(f'full NP with random row order (200 reps): E2 inconsistent mean {np.mean(flips):.1f} [p5 {np.percentile(flips,5):.0f}, p95 {np.percentile(flips,95):.0f}] (file order gives 111)')
