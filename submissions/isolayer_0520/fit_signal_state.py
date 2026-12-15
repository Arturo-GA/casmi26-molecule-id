"""Fit the deployable signal state of deploy_signals.py (isolayer_0520, 3-dic-2026).

Writes datasets/casmi26-isolayer/state/ = the state the bench applied to P-panel queries: bt bond-type rate tables
and the two btml LightGBM cleavage models fitted on ALL F-panel S2 training rows (signals_bt / signals_btml fold 'P'),
plus the RDKit NP_Score model (publicnp.model.gz, BSD licence notice included). Reads experiments/sigbench_20261202
files only (never imports or writes there).

  .venv\\Scripts\\python.exe submissions\\isolayer_0520\\fit_signal_state.py [--force]
  # fold states for the parity test (bench F-panel test rows), written outside the dataset:
  .venv\\Scripts\\python.exe submissions\\isolayer_0520\\fit_signal_state.py --out <dir>\\P --folds 0,1,2,3,4 --folds-dir <dir>
"""
import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import deploy_signals as DS  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bench', default=str(ROOT / 'experiments' / 'sigbench_20261202'))
    ap.add_argument('--out', default=str(ROOT / 'datasets' / 'casmi26-isolayer' / 'state'))
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--folds', default='', help='identity folds for parity-only states, e.g. 0,1,2,3,4')
    ap.add_argument('--folds-dir', default=None)
    ap.add_argument('--force', action='store_true', help='overwrite an existing state directory')
    a = ap.parse_args()
    out = Path(a.out)
    if (out / 'manifest.json').exists() and not a.force:
        sys.exit(f'{out} already holds a state (manifest.json); use --force to overwrite')
    folds = [int(x) for x in a.folds.split(',') if x.strip()]
    t0 = time.time()
    mans = DS.fit_state(a.bench, out, workers=a.workers, folds=folds, folds_dir=a.folds_dir, log=print)
    for k, man in mans.items():
        d = out if k == 'P' else Path(a.folds_dir) / f'fold{k}'
        tot = sum(v['bytes'] for v in man['files'].values())
        print(f'state {k}: {d}  {tot / 1e6:.2f} MB  ' +
              ', '.join(f'{n} {v["bytes"] / 1e3:.0f} kB' for n, v in man['files'].items()))
        print(f'   bt keys {man["bt"]["n_keys"]} gt {man["bt"]["gt"]:.4f} gd {man["bt"]["gd"]:.4f} rows '
              f'{man["bt"]["n_train_rows"]} | btml pairs truth {man["btml"]["n_truth_pairs"]} decoy '
              f'{man["btml"]["n_decoy_pairs"]}')
    print(json.dumps(dict(seconds=round(time.time() - t0, 1)), indent=1))


if __name__ == '__main__':
    main()
