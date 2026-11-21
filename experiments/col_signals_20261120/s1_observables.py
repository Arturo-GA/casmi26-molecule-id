"""S1 build: per-molecule acquisition observables for enveda-180 (and the same table for test / np-examples).

No structures used here. Output: results/obs_e180.parquet, results/obs_np.parquet, results/obs_test.parquet
"""
from pathlib import Path

import numpy as np
import pandas as pd

R = Path(__file__).resolve().parent / 'results'
A7 = {'[M+H]+': 'MH', '[M-H]-': 'MmH', '[M+CH2O2-H]-': 'FA', '[M+Na]+': 'Na', '[M+NH4]+': 'NH4',
      '[M+K]+': 'K', '[M+Cl]-': 'Cl'}
CEMAP = {'20': '20', '40': '40', '60': '60', '20,40,60': 'st', '-20': '20', '-40': '40', '-60': '60',
         '-60,-40,-20': 'st'}
EPS = 1e-4


def build(s: pd.DataFrame, key: str) -> pd.DataFrame:
    s = s[s.adduct.isin(A7)].copy()
    s['a'] = s.adduct.map(A7)
    s['ce'] = s.collision_energy_orig.map(CEMAP)
    s['tic'] = np.log10(s.base_peak_intensity * s.sum_int)
    s['bpi'] = np.log10(s.base_peak_intensity)
    sv = s.prec_int / s.sum_int
    s['lsurv'] = np.log10(sv + EPS)
    s['ent'] = s.entropy
    s['depth'] = s.wmz / s.precursor_mz
    s['nfr'] = np.log10(s.n_ge1pct)
    s['m1r'] = np.where(s.prec_int > 0.05, s.m1_int / s.prec_int.replace(0, np.nan), np.nan)
    s['m2r'] = np.where(s.prec_int > 0.05, s.m2_int / s.prec_int.replace(0, np.nan), np.nan)
    pres = pd.crosstab(s[key], s['a']).gt(0).astype(np.float32)
    out = pd.DataFrame(index=pres.index)
    for a in A7.values():
        out['has_' + a] = pres[a] if a in pres else 0.0
    out['n_spec'] = s.groupby(key).size()
    out['pmz_MH'] = s[s.a == 'MH'].groupby(key).precursor_mz.mean()
    sc = s.dropna(subset=['ce'])
    for var in ('tic', 'lsurv', 'ent', 'depth', 'nfr', 'bpi'):
        p = sc.pivot_table(index=key, columns=['a', 'ce'], values=var, aggfunc='mean')
        for (a, ce) in p.columns:
            if a in ('MH', 'MmH') or (a in ('Na', 'FA', 'NH4') and var in ('tic', 'lsurv')):
                out[f'{var}_{a}_{ce}'] = p[(a, ce)]
    # isotope ratios of the surviving precursor (20 eV or stepped), MH and MmH
    for a in ('MH', 'MmH'):
        x = s[(s.a == a) & s.ce.isin(['20', 'st'])]
        out[f'm1r_{a}'] = x.groupby(key).m1r.mean()
        out[f'm2r_{a}'] = x.groupby(key).m2r.mean()
    g = lambda c: out[c] if c in out else np.nan  # noqa: E731
    # concentration-free ratios
    out['d_posneg_40'] = g('tic_MH_40') - g('tic_MmH_40')
    out['d_posneg_st'] = g('tic_MH_st') - g('tic_MmH_st')
    out['d_MH_Na_st'] = g('tic_MH_st') - g('tic_Na_st')
    out['d_MH_Na_40'] = g('tic_MH_40') - g('tic_Na_40')
    out['d_MH_FA_40'] = g('tic_MH_40') - g('tic_FA_40')
    out['d_MmH_FA_40'] = g('tic_MmH_40') - g('tic_FA_40')
    # energy dependence (same adduct)
    for a in ('MH', 'MmH'):
        out[f'dtic_{a}_20_40'] = g(f'tic_{a}_20') - g(f'tic_{a}_40')
        out[f'dtic_{a}_40_60'] = g(f'tic_{a}_40') - g(f'tic_{a}_60')
        out[f'dtic_{a}_st_40'] = g(f'tic_{a}_st') - g(f'tic_{a}_40')
        out[f'dbpi_{a}_40_60'] = g(f'bpi_{a}_40') - g(f'bpi_{a}_60')
    return out


def main():
    s = pd.read_parquet(R / 'enveda_spectra.parquet')
    e = build(s[s.ingest_lib == 'enveda-180'], 'inchikey14')
    e.to_parquet(R / 'obs_e180.parquet')
    n = build(s[s.ingest_lib == 'enveda-np-examples'], 'inchikey14')
    n.to_parquet(R / 'obs_np.parquet')
    t = build(pd.read_parquet(R / 'test_spectra.parquet'), 'molecule_id')
    t.to_parquet(R / 'obs_test.parquet')
    print('e180', e.shape, 'np', n.shape, 'test', t.shape)
    cov = pd.DataFrame({'e180': e.notna().mean(), 'test': t.reindex(columns=e.columns).notna().mean(),
                        'e180_sd': e.std(), 'test_sd': t.reindex(columns=e.columns).std()})
    pd.set_option('display.width', 200)
    pd.set_option('display.max_rows', 200)
    print(cov.round(3).to_string())


if __name__ == '__main__':
    main()
