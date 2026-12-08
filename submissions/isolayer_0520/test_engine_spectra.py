"""Local check of engine_features.query_spectra against the bench query spectra (isolayer_0520).

The bench builder took query spectra from the cleaned train cache (casmi.build.build_spec_cache, which applies
casmi clean_peaks(floor 0.001, top 512, > precursor + 2 Da) to the raw train rows). At test time the layer cleans the
raw test rows with the same function and parameters. train.parquet is not on this laptop, so the raw path is checked
by construction plus two runnable checks:
  1. the bench spectra (already cleaned) fed back as test-format rows come out identical (clean_peaks is idempotent
     on its own output) with the same mode, adduct, precursor, mean collision energy / count and target mass;
  2. the visible competition test.parquet (400 molecules) converts without error (counts reported).
Run: .venv\\Scripts\\python.exe submissions\\isolayer_0520\\test_engine_spectra.py [n_queries]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding='utf-8')
ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / 'experiments' / 'sigbench_20261202'
sys.path.insert(0, str(EXP / 'data' / 'code'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from casmi import chem  # noqa: E402
from casmi.spectra import clean_peaks  # noqa: E402
import engine_features as EF  # noqa: E402

def main(n_q=300, seed=0):
    sp = pd.read_parquet(EXP / 'data' / 'bench' / 'spectra.parquet')
    q = pd.read_parquet(EXP / 'data' / 'bench' / 'queries.parquet')
    rng = np.random.default_rng(seed)
    qs = rng.choice(sorted(sp.qid.unique()), n_q, replace=False)
    sub = sp[sp.qid.isin(qs)].sort_values(['qid', 'row'])
    tg = q.set_index('qid').target
    n_sp = n_eq = 0
    bad, dt = [], []
    for qid, g in sub.groupby('qid'):
        rows = pd.DataFrame({'adduct': g.adduct.values,
                             'ionization_mode': np.where(g['mode'].values > 0, 'positive', 'negative'),
                             'precursor_mz': g.prec.values,
                             # one energy per spectrum with the bench mean; the count is checked separately
                             'collision_energy_ev': [([float(c)] * int(n) if n > 0 and np.isfinite(c) else [])
                                                     for c, n in zip(g.ce.values, g.ce_n.values)],
                             'ms2_mzs': list(g.mz.values), 'ms2_normalized_intensities': list(g.it.values)})
        got = EF.query_spectra(rows, clean_peaks, set(chem.TEST_ADDUCTS))
        exp = g.to_dict('records')
        if len(got) != len(exp):
            bad.append((qid, 'count', len(got), len(exp)))
            continue
        for a, b in zip(got, exp):
            n_sp += 1
            bm, bi = np.asarray(b['mz'], np.float32).astype(np.float64), np.asarray(b['it'], np.float32).astype(np.float64)
            ok = (len(a['mz']) == len(bm) and a['mode'] == int(b['mode']) and a['adduct'] == b['adduct']
                  and abs(a['prec'] - float(b['prec'])) < 1e-9 and a['ce_n'] == int(b['ce_n'])
                  and ((np.isnan(a['ce']) and np.isnan(b['ce'])) or abs(a['ce'] - float(b['ce'])) < 1e-9))
            if ok and len(bm):
                ok = bool(np.array_equal(a['mz'], bm) and np.array_equal(a['it'], bi))
            n_eq += int(ok)
            if not ok and len(bad) < 5:
                bad.append((qid, len(a['mz']), len(bm), a['mode'], b['mode'], a['adduct'], b['adduct'], a['ce'], b['ce']))
        nm = chem.neutral_mass(np.array([s['prec'] for s in got]), np.array([s['adduct'] for s in got]))
        dt.append(abs(float(np.nanmedian(nm)) - float(tg[qid])))
    print(f'bench: queries {len(qs)}, spectra {n_sp}, identical {n_eq}; target max diff {max(dt):.3g}; problems {bad[:5]}')
    te = pd.read_parquet(ROOT / 'data' / 'test.parquet')
    n_mol = n_ok = n_spec = 0
    for mid, g in te.groupby('molecule_id', sort=False):
        got = EF.query_spectra(g, clean_peaks, set(chem.TEST_ADDUCTS))
        n_mol += 1; n_ok += int(len(got) > 0); n_spec += len(got)
        assert all(len(s['mz']) == len(s['it']) and s['mode'] in (1, -1) for s in got)
    print(f'visible test: molecules {n_mol}, with spectra {n_ok}, spectra kept {n_spec} of {len(te)}')
    assert n_eq == n_sp and not bad and max(dt) < 1e-9
    print('PASS')


if __name__ == '__main__':
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 300)
