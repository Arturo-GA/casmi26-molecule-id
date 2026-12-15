"""Pod diagnostic 4: the m_068354 difference is the merged-spectrum adduct tie-break, not the GPU (sigbench_20261202, Enmienda 21).

casmi/engine.py (v3 code, line 356) labels each merged spectrum with ad = max(set(adducts), key=adducts.count). When
two adducts tie, the winner is the first in the set's iteration order, which depends on the per-process string hash
seed (PYTHONHASHSEED, random by default). m_068354 has two [M-H]- and two [M+CH2O2-H]- negative spectra.
Test: find one hash seed for each winner, then run engine_features.py (the cell's code path) with each seed on the GPU
and on the CPU, and compare the four outputs row by row (mid, pid) over all engine features. Expected if the
hypothesis holds: same seed, GPU vs CPU within the platform noise (<= 1.5e-5) for every molecule; different seeds,
identical except for molecules with a tie, on either device.
Usage (pod): /root/venv/bin/python -B seed_check.py
"""
import json
import os
import subprocess
import sys
import time

import pandas as pd

sys.path.insert(0, '/root/gpucheck')
from stress_gpu import EF, MIDS, O, TEST, compare  # noqa: E402

ADDUCTS = ['[M-H]-', '[M+CH2O2-H]-', '[M+CH2O2-H]-', '[M-H]-']   # m_068354 negative spectra, in test order
SNIP = f'adducts={ADDUCTS!r}; print(max(set(adducts), key=adducts.count))'


def winner(seed):
    env = dict(os.environ, PYTHONHASHSEED=str(seed))
    return subprocess.run([sys.executable, '-I', '-c', SNIP], env=env, capture_output=True, text=True).stdout.strip()


def main():
    wins = {s: winner(s) for s in range(12)}
    print(json.dumps(dict(tie_winner_by_seed=wins)), flush=True)
    seeds = {}
    for s, w in wins.items():
        seeds.setdefault(w, s)
    assert len(seeds) == 2, wins
    os.makedirs(f'{O}/seedcheck', exist_ok=True)
    procs = {}
    cores = {'cuda': '20-23', 'cpu': '0-3'}
    t0 = time.time()
    for w, s in seeds.items():
        for dev in ('cuda', 'cpu'):
            tag = f'{dev}_seed{s}'
            env = dict(os.environ, PYTHONHASHSEED=str(s), OMP_NUM_THREADS='4', MKL_NUM_THREADS='4',
                       NUMBA_NUM_THREADS='4', PYTHONIOENCODING='utf-8')
            core = cores[dev] if s == min(seeds.values()) else ('24-27' if dev == 'cuda' else '8-11')
            log = open(f'{O}/seedcheck/{tag}.log', 'w', encoding='utf-8')
            procs[tag] = (w, s, dev, subprocess.Popen(
                ['taskset', '-c', core, sys.executable, '-B', EF, '--test', TEST, '--train',
                 '/kaggle/input/absent/train.parquet', '--out', f'{O}/seedcheck/{tag}.parquet', '--mids', MIDS,
                 '--work', f'/kaggle/working/isolayer_work_{tag}', '--reuse-work', '/kaggle/working/work',
                 '--device', dev], env=env, stdout=log, stderr=subprocess.STDOUT))
    rc = {tag: p[3].wait() for tag, p in procs.items()}
    print(json.dumps(dict(returncodes=rc, wall_s=round(time.time() - t0, 1))), flush=True)
    out = {tag: pd.read_parquet(f'{O}/seedcheck/{tag}.parquet') for tag in procs if rc[tag] == 0}
    for tag in out:
        info = json.load(open(f'{O}/seedcheck/{tag}.parquet.json', encoding='utf-8'))
        print(json.dumps(dict(run=tag, tie_winner=procs[tag][0], device=info['device'], molecules=info['molecules_done'],
                              rows=info['rows'])), flush=True)
    sa, sb = sorted(seeds.values())
    pairs = [(f'cuda_seed{sa}', f'cpu_seed{sa}'), (f'cuda_seed{sb}', f'cpu_seed{sb}'),
             (f'cuda_seed{sa}', f'cuda_seed{sb}'), (f'cpu_seed{sa}', f'cpu_seed{sb}')]
    ref40 = pd.read_parquet(f'{O}/C40/isolayer_engine_features.parquet')
    for a, b in pairs:
        if a in out and b in out:
            print(json.dumps(dict(compare=f'{a} vs {b}', **compare(out[b], out[a]))), flush=True)
    for tag in out:
        print(json.dumps(dict(compare=f'{tag} vs C40 (random seed)', **compare(ref40, out[tag]))), flush=True)


if __name__ == '__main__':
    main()
