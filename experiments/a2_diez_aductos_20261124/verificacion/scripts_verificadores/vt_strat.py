import pandas as pd, numpy as np
from pathlib import Path
RUN = Path(r'C:\Kaggle\CASMI 2026\experiments\a2_diez_aductos_20261124\runs\20261124T221306Z_oculto_np')
m = pd.read_csv(RUN / 'molecules.csv')
for conv in ('train', 'hidden'):
    x = m[m.conv == conv]
    excl = x[~x.VT_keep.astype(bool)]
    has_neg = excl.polarity.isin(['neg', 'mixed'])
    pos_only = excl[excl.polarity == 'pos']
    print(conv, 'VT excluded', len(excl), '| with a negative spectrum (always in the notrestpos VT stratum):', int(has_neg.sum()),
          '| positive-only (in VT stratum only if library_max>=0.825 or ExtLib moved rank 1):', len(pos_only),
          '| of these, ExtLib truth reachable (A or B):', int(pos_only.EXT_reachable_AB.astype(bool).sum()))
    print('   ', excl[['inchikey14', 'polarity', 'adducts', 'target_ppm', 'EXT_reachable_AB']].to_string(index=False))
print('NP molecules by polarity class:', m[m.conv == 'hidden'].polarity.value_counts().to_dict())
