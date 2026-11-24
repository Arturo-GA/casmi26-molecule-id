import numpy as np, pandas as pd
R = r'C:\Kaggle\CASMI 2026\experiments\a2_diez_aductos_20261124\runs\20261124T221306Z_oculto_np'
m = pd.read_csv(R + r'\molecules.csv'); e = pd.read_csv(R + r'\molecules_e180.csv.gz'); s = pd.read_csv(R + r'\spectra.csv')
FREE, FULL, W, LEAD = 3.0, 8.0, 0.15, 5.0
print('=== convention risk: penalised / rank1-vulnerable if the hidden test were train-style')
for c in (-1.5, -1.0, -0.75, -0.5, -0.25, 0.0):
    out = []
    for nm, d in (('NP', m), ('E180', e)):
        for conv in ('train', 'hidden'):
            x = d[(d.conv == conv) & d.MP_has_prior]
            dd = (x.MP_ppm - c).abs()
            out.append(f'{nm}-{conv}: {int((dd > FREE).sum())}/{int((dd > LEAD).sum())}')
    print(f' c={c:+.2f}  ' + '  '.join(out))
# a wider free band centred between conventions
for c, fr in ((-0.75, 3.75), (-0.75, 3.5), (-1.0, 3.5)):
    out = []
    for nm, d in (('NP', m), ('E180', e)):
        for conv in ('train', 'hidden'):
            x = d[(d.conv == conv) & d.MP_has_prior]
            dd = (x.MP_ppm - c).abs()
            out.append(f'{nm}-{conv}: {int((dd > fr).sum())}/{int((dd > fr + 2).sum())}')
    print(f' c={c:+.2f}, free {fr}: ' + '  '.join(out))
print('\n=== (a) margins of the hard windows')
for conv in ('train', 'hidden'):
    x = m[m.conv == conv]
    print(f' {conv}: max |target_ppm| {x.target_ppm.abs().max():.2f} ppm; molecules with |target_ppm| > 5: {int((x.target_ppm.abs() > 5).sum())}, > 7: {int((x.target_ppm.abs() > 7).sum())}')
    ss = s[s.conv == conv]
    bad = ss[~ss.W10_keep]
    print(f'   per-spectrum W10 failures: {len(bad)} -> ' + '; '.join(f'{a} {p:.2f} ppm' for a, p in zip(bad.adduct, bad.nm_ppm)))
    print(f'   per-spectrum |nm_ppm| > 7: {int((ss.nm_ppm.abs() > 7).sum())} of {len(ss)}; by adduct', ss[ss.nm_ppm.abs() > 7].adduct.value_counts().to_dict())
# rule of three / exact upper bound for 0 of 250
print(' one-sided 95% upper bound for 0/250:', round(1 - 0.05 ** (1 / 250), 4))
