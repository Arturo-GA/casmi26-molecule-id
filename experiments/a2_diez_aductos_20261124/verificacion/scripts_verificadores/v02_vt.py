import sys
sys.path.insert(0, 'C:/Users/Arturo/AppData/Local/Temp/claude/eb800354dc7f5661/bdeb9e28-9b75-4666-9d53-2a188cb062a0/scratchpad/a2_verify')
import pandas as pd, numpy as np
from stats_util import wil
R = r'C:\Kaggle\CASMI 2026\experiments\a2_diez_aductos_20261124\runs\20261124T221306Z_oculto_np'
m = pd.read_csv(R + r'\molecules.csv')
e = pd.read_csv(R + r'\molecules_e180.csv.gz')
print('e180', e.shape, e.conv.value_counts().to_dict())
for conv in ('train', 'hidden'):
    x = m[m.conv == conv]; y = e[e.conv == conv]
    print('==', conv)
    print(' NP  VT excl', wil(int((~x.VT_keep).sum()), len(x)))
    print(' E180 VT excl', wil(int((~y.VT_keep).sum()), len(y)))
    for nm, d in (('NP', x), ('E180', y)):
        lo = int((d.target_ppm < -3.0).sum()); hi = int((d.target_ppm > 4.6).sum())
        print(f'  {nm}: low side {lo}, high side {hi}; polarity of excluded', d[~d.VT_keep].polarity.value_counts().to_dict(),
              '; polarity mix of panel', d.polarity.value_counts().to_dict())
    print(' M quantiles NP', x.M.quantile([.1, .25, .5, .75, .9]).round(1).tolist())
    print(' M quantiles E180', y.M.quantile([.1, .25, .5, .75, .9]).round(1).tolist())
    bins = [0, 150, 200, 250, 300, 400, 500, 700, 5000]
    y = y.assign(b=pd.cut(y.M, bins)); x = x.assign(b=pd.cut(x.M, bins))
    rate = y.groupby('b', observed=False).VT_keep.apply(lambda s: (~s).mean())
    cnt = y.groupby('b', observed=False).size()
    npc = x.groupby('b', observed=False).size()
    npe = x.groupby('b', observed=False).VT_keep.apply(lambda s: int((~s).sum()))
    tab = pd.DataFrame({'e180_n': cnt, 'e180_rate': rate.round(4), 'np_n': npc, 'np_excl': npe})
    print(tab.to_string())
    exp = float((rate.fillna(0) * npc).sum())
    print(f' expected NP VT exclusions given e180 rate by M bin: {exp:.2f} (observed {int((~x.VT_keep).sum())})')
    rate2 = y.groupby(['b', 'polarity'], observed=False).VT_keep.apply(lambda s: (~s).mean())
    npc2 = x.groupby(['b', 'polarity'], observed=False).size()
    exp2 = float((rate2.reindex(npc2.index).fillna(0) * npc2).sum())
    print(f' expected given e180 rate by M bin x polarity: {exp2:.2f}')
    x_abs = (x.target_ppm * x.M * 1e-3); y_abs = (y.target_ppm * y.M * 1e-3)
    print(' |abs err| mDa quantiles (50/90/95/99) NP', x_abs.abs().quantile([.5, .9, .95, .99]).round(3).tolist(),
          ' E180', y_abs.abs().quantile([.5, .9, .95, .99]).round(3).tolist())
    print(' signed ppm median/sd NP', round(x.target_ppm.median(), 3), round(x.target_ppm.std(), 3),
          ' E180', round(y.target_ppm.median(), 3), round(y.target_ppm.std(), 3))
    # robust spread: MAD-based sigma of ppm and of mDa
    for nm, d, a in (('NP', x, x_abs), ('E180', y, y_abs)):
        mad_ppm = 1.4826 * (d.target_ppm - d.target_ppm.median()).abs().median()
        mad_mda = 1.4826 * (a - a.median()).abs().median()
        print(f'  {nm}: robust sigma ppm {mad_ppm:.3f}, robust sigma mDa {mad_mda:.3f}, median mDa {a.median():.3f}')
xh = m[m.conv == 'hidden']; yh = e[e.conv == 'hidden']
xt = m[m.conv == 'train']; yt = e[e.conv == 'train']
for lo, hi in ((-3.0, 4.6), (-4.5, 3.1), (-4.6, 4.6), (-5.0, 5.0), (-4.0, 4.6), (-6, 6), (-10, 10)):
    f = lambda d: int(((d.target_ppm < lo) | (d.target_ppm > hi)).sum())
    print(f' VT window [{lo},{hi}] hidden: NP excl {f(xh)}, E180 excl {f(yh)} | train: NP {f(xt)}, E180 {f(yt)}')
