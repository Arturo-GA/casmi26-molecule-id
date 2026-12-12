"""EXP102 B-1: independent paired bootstrap of Codex's GLACIER intensity-weighting change.

Codex's own pairs file already reports a 95% interval of -0.00329 to +0.00824. This recomputes it from
its per-molecule reciprocal ranks, paired by molecule and stratified by group (so each replica keeps the
panel's 294/250/63 composition), with 2000 replicas - and adds the two numbers that decide a submission:
the probability the change is actually negative, and the same interval restricted to the molecules it
touches at all.
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / 'investigacion/codex/glacier_intensidad_panel.csv'
B = 2000


def boot(d, label):
    g = d.grupo.to_numpy()
    diff = (d.rr_intensidad - d.rr_uniforme).to_numpy()
    idx_by_g = {x: np.where(g == x)[0] for x in np.unique(g)}
    rng = np.random.default_rng(11)
    reps = np.empty(B)
    for b in range(B):
        take = np.concatenate([rng.choice(ix, ix.size, replace=True) for ix in idx_by_g.values()])
        reps[b] = diff[take].mean()
    lo, hi = np.percentile(reps, [2.5, 97.5])
    print(f'{label}: n {len(d)} | delta {diff.mean():+.5f} | 95% [{lo:+.5f}, {hi:+.5f}] | '
          f'P(delta < 0) = {(reps < 0).mean():.3f}')
    return lo, hi


def main():
    d = pd.read_csv(SRC)
    w = d.pivot_table(index=['molecule_id', 'grupo'], columns='arm', values='rr').reset_index()
    w = w.rename(columns={'intensidad': 'rr_intensidad', 'uniforme': 'rr_uniforme',
                          'replay': 'rr_replay'})
    cols = [c for c in w.columns if c.startswith('rr_')]
    print(f'arms present: {cols}')
    if 'rr_intensidad' not in w or 'rr_uniforme' not in w:
        print('the two arms needed are not both in the file'); return
    w = w.dropna(subset=['rr_intensidad', 'rr_uniforme'])
    boot(w, 'all 607, paired and stratified by group')
    t = w[w.rr_intensidad != w.rr_uniforme]
    print(f'\nmolecules whose reciprocal rank actually changes: {len(t)} of {len(w)}')
    if len(t):
        gain = int((t.rr_intensidad > t.rr_uniforme).sum())
        print(f'  of those, {gain} improve and {len(t) - gain} worsen')
        boot(t, 'only the molecules it touches')
    for grp, sub in w.groupby('grupo'):
        boot(sub, f'group {grp}')


if __name__ == '__main__':
    main()
