import sys; sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import pyarrow.parquet as pq, pyarrow.compute as pc, pyarrow as pa
import pandas as pd, numpy as np
path = sys.argv[1]
cols = ['ingest_lib', 'inchikey14', 'adduct', 'ionization_mode', 'instrument_type', 'collision_energy_ev', 'normalized_smiles', 'precursor_mz', 'num_peaks']
pf = pq.ParquetFile(path)
parts = []
for i in range(pf.num_row_groups):
    t = pf.read_row_group(i, columns=cols)
    m = pc.is_in(t['ingest_lib'], value_set=pa.array(['enveda-np-examples']))
    t = t.filter(m)
    if t.num_rows:
        parts.append(t.to_pandas())
df = pd.concat(parts, ignore_index=True)
print('rows', len(df), 'molecules', df.inchikey14.nunique())
print(df.instrument_type.value_counts().to_dict())
print('adducts', df.adduct.value_counts().to_dict())
print('polarity', df.ionization_mode.value_counts().to_dict())
g = df.groupby('inchikey14')
nspec = g.size()
print('spectra per molecule: median', nspec.median(), 'dist', nspec.value_counts().sort_index().to_dict())
ads = g.adduct.apply(set)
has_h = ads.apply(lambda s: '[M+H]+' in s)
has_ice = ads.apply(lambda s: bool(s & {'[M+H]+', '[M+Na]+'}))
has_neg = g.ionization_mode.apply(lambda s: (s == 'negative').any())
all_pos = g.ionization_mode.apply(lambda s: (s == 'positive').all())
only_neg = g.ionization_mode.apply(lambda s: (s == 'negative').all())
proxy = ads.apply(lambda s: bool(s & {'[M+NH4]+', '[M-H2O+H]+'}))
print('mol with [M+H]+', has_h.mean().round(3), '| with ICE-covered adduct', has_ice.mean().round(3), '| GLACIER-blind (no [M+H]+)', (~has_h).mean().round(3), '| blind but proxy', ((~has_h) & proxy).mean().round(3))
print('mol with any negative', has_neg.mean().round(3), '| all positive', all_pos.mean().round(3), '| only negative', only_neg.mean().round(3))
print('mol w/ [M+H]+ or [M-H]- (N-1c usable)', ads.apply(lambda s: bool(s & {'[M+H]+','[M-H]-'})).mean().round(3))
# CE
ce = df.collision_energy_ev.apply(lambda v: len(v) if isinstance(v, (list, np.ndarray)) else 1)
print('ce list lengths', ce.value_counts().to_dict())
cev = df.collision_energy_ev.apply(lambda v: float(np.mean(v)) if isinstance(v, (list, np.ndarray)) and len(v) else (float(v) if v is not None else np.nan))
print('ce mean dist', cev.describe().round(1).to_dict())
# heavy atoms / mass
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors
RDLogger.DisableLog('rdApp.*')
smi = g.normalized_smiles.first()
ha, mw, sug = [], [], 0
glyco = Chem.MolFromSmarts('[OX2;R][CX4;R][OX2;R0;!H1][#6]')  # crude: anomeric O-C(ring O)-O
hex_ring = Chem.MolFromSmarts('[C;R1]1[C;R1]([OH])[C;R1]([OH])[C;R1](O)[C;R1](CO)O1')
for s in smi:
    m = Chem.MolFromSmiles(s)
    if m is None: continue
    ha.append(m.GetNumHeavyAtoms()); mw.append(Descriptors.ExactMolWt(m))
    if m.HasSubstructMatch(hex_ring): sug += 1
ha = np.array(ha); mw = np.array(mw)
print('heavy atoms median', np.median(ha), 'p25/p75', np.percentile(ha, [25, 75]), '>30:', (ha > 30).mean().round(3), '>40:', (ha > 40).mean().round(3))
print('mass median', np.median(mw).round(1), '>600:', (mw > 600).mean().round(3))
print('hexose-ring (crude glycoside) share', round(sug / len(ha), 3))
