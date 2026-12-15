"""Pod check 5: the notebook cell itself, in scoring-run mode, on the GPU (sigbench_20261202, Enmienda 21).

Executes submissions/isolayer_0520/isolayer_cell.py (the cell appended to the 0.520 notebook, now with
PYTHONHASHSEED=0 for its runner) exactly as the notebook would at the end of a scoring run:
  ROOT=/kaggle/working, which holds the spectrum cache work/ (the path the 0.520 leaves behind);
  COMP=the competition folder (test.parquet only; train.parquet is absent on the pod, so the cache must be reused);
  IS_RERUN=True (no 12-molecule limit, no processed-from filter), RUN_PIPELINE=True;
  NB_T0 = now - 7 h, so the cell computes its normal full budget (55 min) from the 8.75 h guard;
  submission.csv = the 400 visible-test lists of G400 (sub400_pre.csv).
It runs on 4 CPU cores like the T4 machines. The cell's own checks (columns, molecule order, candidate sets) decide
whether submission.csv is replaced. The outputs are copied to /kaggle/working/gpucheck/CELL400 in the layout of the
other runs (submission_isolayer.csv = the final submission.csv).
Usage (pod): taskset -c 0-3 /root/venv/bin/python -B cell_sim.py CELL_FILE SUB_CSV
"""
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

W = Path('/kaggle/working')
OUT = W / 'gpucheck' / 'CELL400'


def main():
    cell, sub = Path(sys.argv[1]), Path(sys.argv[2])
    for f in ('submission.csv', 'submission_pre_isolayer.csv', 'submission_isolayer.csv', 'isolayer_audit.json'):
        (W / f).unlink(missing_ok=True)
    shutil.rmtree(W / 'isolayer_work', ignore_errors=True)
    shutil.copyfile(sub, W / 'submission.csv')
    OUT.mkdir(parents=True, exist_ok=True)
    g = dict(__name__='__cell__', ROOT=str(W), COMP='/kaggle/input/enveda-CASMI26-molecule-id-mass-spectra',
             IS_RERUN=True, RUN_PIPELINE=True, NB_T0=time.time() - 7 * 3600)
    smi = subprocess.Popen(['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits', '-lms', '1000'],
                           stdout=subprocess.PIPE, text=True)
    t0 = time.time()
    exec(compile(cell.read_text(encoding='utf-8'), str(cell), 'exec'), g)
    wall = time.time() - t0
    smi.terminate()
    peak = max([int(x) for x in smi.communicate()[0].split() if x.strip().isdigit()] or [0])
    IL = g['_IL']
    shutil.copyfile(W / 'submission.csv', OUT / 'submission_isolayer.csv')
    for f in ('submission_pre_isolayer.csv', 'isolayer_audit.json', 'isolayer_engine_features.parquet',
              'isolayer_engine_features.parquet.json', 'isolayer_mids.txt'):
        if (W / f).is_file():
            shutil.copyfile(W / f, OUT / f)
    rep = dict(cell=str(cell), cell_sha256=__import__('hashlib').sha256(cell.read_bytes()).hexdigest(), wall_s=round(wall, 1),
               gpu_mem_used_peak_mib_all_processes=peak, IL=IL)
    (OUT / 'run_summary.json').write_text(json.dumps(rep, indent=1, default=str), encoding='utf-8')
    print('CELL400', json.dumps(dict(wall_s=rep['wall_s'], status=IL.get('status'), budget_s=IL.get('budget_s'),
                                     returncode=IL.get('returncode'), engine=(IL.get('runner') or {}).get('engine'),
                                     layer=(IL.get('runner') or {}).get('layer')), default=str), flush=True)


if __name__ == '__main__':
    main()
