import pandas as pd, numpy as np
R = r'C:\Kaggle\CASMI 2026\experiments\a2_diez_aductos_20261124\runs\20261124T221306Z_oculto_np'
m = pd.read_csv(R + r'\molecules.csv')
print(m.shape, m.conv.value_counts().to_dict())
for conv in ('train', 'hidden'):
    x = m[m.conv == conv]
    print('==', conv)
    print(' polarity', x.polarity.value_counts().to_dict())
    print(' n_spectra median/mean', x.n_spectra.median(), round(x.n_spectra.mean(), 3))
    for g in ('W10_keep', 'W30_keep', 'GEN_keep', 'VT_keep', 'LOTUS_keep', 'PC_tier_ok'):
        print(' ', g, 'excluded', int((~x[g]).sum()))
    print(' VT excluded rows:')
    v = x[~x.VT_keep][['inchikey14', 'M', 'n_spectra', 'polarity', 'adducts', 'target_ppm']]
    v = v.assign(abs_err_mDa=(v.target_ppm * v.M * 1e-3).round(3))
    print(v.sort_values('target_ppm').to_string())
    print(' PC tier below floor:', x[~x.PC_tier_ok][['inchikey14', 'M', 'adducts']].to_string())
