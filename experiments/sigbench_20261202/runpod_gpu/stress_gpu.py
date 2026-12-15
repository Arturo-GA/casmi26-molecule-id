"""Pod diagnostic 3: how often does a fresh GPU engine process give off-tolerance FPNet features? (sigbench_20261202, Enmienda 21)

G40 (fresh process, first GPU run of the pod) gave FPNet-derived features for m_068354 that differ from the CPU by up
to 0.32 (fz_z), while G40b (same inputs, fresh process) matches the pod CPU run C40 within 1.5e-5, and a long-lived
process that replays the same 40 molecules (diag_seq_gpu.py: default and MATH SDPA passes, 160 bank calls checked
against the CPU) stayed within 9.1e-6. This script runs engine_features.py itself (the code path of the cell) on the
GPU R times, each in a fresh process like the runner, and compares every run with the pod CPU run C40, row by row
(mid, pid), over all engine features. A molecule is flagged when any feature differs by more than 1e-3 in absolute
value. Prints one JSON line per run and a final summary.
Usage (pod): /root/venv/bin/python -B stress_gpu.py R
"""
import json
import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd

EF = '/kaggle/input/casmi26-isolayer/code/engine_features.py'
O = '/kaggle/working/gpucheck'
REF = f'{O}/C40/isolayer_engine_features.parquet'
MIDS = f'{O}/G40/isolayer_mids.txt'
TEST = '/kaggle/input/enveda-CASMI26-molecule-id-mass-spectra/test.parquet'
KEYS = ['mid', 'pid', 'key', 'formula', 'smiles', 'cmass', 'train_sid', 'target']


def compare(ref, run):
    m = ref.merge(run, on=['mid', 'pid'], suffixes=('_r', '_g'), how='outer', indicator=True)
    only = int((m['_merge'] != 'both').sum())
    m = m[m['_merge'] == 'both']
    cols = [c for c in ref.columns if c not in KEYS]
    per_mid, worst = {}, {}
    for c in cols:
        a, b = m[c + '_r'].to_numpy(np.float64), m[c + '_g'].to_numpy(np.float64)
        d = np.where(np.isnan(a) & np.isnan(b), 0.0, np.abs(a - b))
        d = np.where(np.isnan(d), np.inf, d)
        worst[c] = float(d.max()) if len(d) else 0.0
        s = pd.Series(d, index=m['mid'].to_numpy()).groupby(level=0).max()
        for k, v in s.items():
            per_mid[k] = max(per_mid.get(k, 0.0), float(v))
    flagged = {k: v for k, v in per_mid.items() if v > 1e-3}
    top = sorted(worst.items(), key=lambda kv: -kv[1])[:5]
    return dict(rows_only_one_side=only, max_abs=max(worst.values()), flagged=flagged, worst_features=top)


def main():
    R = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    ref = pd.read_parquet(REF)
    env = dict(os.environ, OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', NUMBA_NUM_THREADS='4', PYTHONIOENCODING='utf-8')
    os.makedirs(f'{O}/stress', exist_ok=True)
    runs = []
    for r in range(R):
        out = f'{O}/stress/r{r}.parquet'
        t0 = time.time()
        p = subprocess.run(['taskset', '-c', '16-19', sys.executable, '-B', EF, '--test', TEST,
                            '--train', '/kaggle/input/absent/train.parquet', '--out', out, '--mids', MIDS,
                            '--work', '/kaggle/working/isolayer_work_stress', '--reuse-work', '/kaggle/working/work',
                            '--device', 'cuda'], env=env, capture_output=True, text=True)
        with open(f'{O}/stress/r{r}.log', 'w', encoding='utf-8') as fh:
            fh.write(p.stdout + '\n--- stderr\n' + p.stderr)
        rec = dict(run=r, returncode=p.returncode, wall_s=round(time.time() - t0, 1))
        if p.returncode == 0:
            info = json.load(open(out + '.json', encoding='utf-8'))
            rec.update(device=info['device'], molecules_done=info['molecules_done'], rows=info['rows'])
            rec.update(compare(ref, pd.read_parquet(out)))
        runs.append(rec)
        print(json.dumps(rec), flush=True)
    flagged = [r for r in runs if r.get('flagged')]
    print(json.dumps(dict(summary='stress', runs=R, ok=sum(r['returncode'] == 0 for r in runs),
                          runs_with_flagged_molecules=len(flagged),
                          flagged=[(r['run'], r['flagged']) for r in flagged],
                          max_abs_clean_runs=max([r['max_abs'] for r in runs if r.get('returncode') == 0 and not r.get('flagged')]
                                                 or [None], key=lambda x: -1 if x is None else x))), flush=True)


if __name__ == '__main__':
    main()
