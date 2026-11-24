import numpy as np, pandas as pd, pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors
RDLogger.DisableLog('rdApp.*')
ROOT = 'C:/Kaggle/CASMI 2026'
E = 0.00054858
keys = ['BBNQQADTFFCFGB', 'GMBQZIIUCVWOCD', 'LUZSWWYKKLTDHU', 'MXYUKLILVYORSK', 'SDIVYZXRQHWCKF', 'JXSVIVRDWWRQRT', 'NODILNFGTFIURN',
        'PRAUVHZJPXOEIF', 'BBMULGJBVDDDNI', 'SLYDIPAXCVVRNY', 'KWBPKUMWVXUSCA', 'ZGLXUQQMLLIKAN']
np_ = pq.read_table(ROOT + '/data/train.parquet', columns=['ingest_lib', 'inchikey14', 'normalized_smiles', 'adduct', 'ionization_mode', 'precursor_mz'],
                    filters=[('ingest_lib', '=', 'enveda-np-examples')]).to_pandas()
mb = pd.read_parquet(ROOT + '/.cache/r80_polarity/recovery_v1/mounts/casmi-2026-spectral-library-massbankharmonized/spectra.parquet',
                     columns=['smiles', 'inchikey', 'exact_mass', 'precursor_mz', 'adduct', 'ion_mode', 'num_peaks', 'is_casmi_subset'])
mb['k14'] = mb.inchikey.astype(str).str[:14]
ext = pd.read_parquet(ROOT + '/research/external/extlib_gnps_full/ext_meta.parquet', columns=['inchikey14', 'adduct', 'ionization_mode', 'precursor_mz', 'source_library'])
for k in keys:
    g = np_[np_.inchikey14 == k]
    M = Descriptors.ExactMolWt(Chem.MolFromSmiles(g.normalized_smiles.iloc[0]))
    print(f'=== {k} M={M:.5f} smiles={g.normalized_smiles.iloc[0][:80]}')
    for a, mo, p in zip(g.adduct, g.ionization_mode, g.precursor_mz):
        ph = p - (E if mo == 'positive' else 0)
        print(f'   query {a:14s} {mo:8s} prec={p:.5f} hidden={ph:.5f}')
    b = mb[mb.k14 == k]
    for _, r in b.head(6).iterrows():
        try:
            mr = Descriptors.ExactMolWt(Chem.MolFromSmiles(r.smiles))
        except Exception:
            mr = float('nan')
        syn = r.exact_mass + (1.007276 if 'pos' in str(r.ion_mode).lower() else -1.007276)
        print(f'   B {str(r.adduct):10s} {str(r.ion_mode):9s} exact_mass={r.exact_mass:.5f} rdkit(B smiles)={mr:.5f} B prec={r.precursor_mz} syn={syn:.5f} casmi_subset={r.is_casmi_subset} npk={r.num_peaks} smiles={str(r.smiles)[:60]}')
    if len(b) > 6:
        print(f'   ... {len(b)} B rows; exact_mass values: {sorted(set(np.round(b.exact_mass, 4)))}; casmi_subset {b.is_casmi_subset.value_counts().to_dict()}')
    a = ext[ext.inchikey14 == k]
    for _, r in a.iterrows():
        print(f'   A {str(r.adduct):18s} {str(r.ionization_mode):9s} prec={r.precursor_mz:.5f} lib={r.source_library}')
