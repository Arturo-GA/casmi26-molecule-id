#!/bin/bash
# Runs of the isolayer GPU check on the pod (sigbench_20261202, Enmienda 21). Each run calls the dataset's
# isolayer_run.py the way the notebook cell does, with a fresh isolayer work dir and --reuse-work pointing at
# /kaggle/working/work (the spectrum cache + pool links, laid out like the 0.520's own work dir). train.parquet is
# deliberately absent: if the reuse path failed, the cache build would fail in plain sight.
# Usage: pod_run.sh TAG DEVICE SUB_CSV [DEADLINE_MIN]
set -uo pipefail
TAG=$1; DEV=$2; SUB=$3; DMIN=${4:-60}
PY=/root/venv/bin/python
OUT=/kaggle/working/gpucheck/$TAG
RUN=/kaggle/input/casmi26-isolayer/code/isolayer_run.py
COMP=/kaggle/input/enveda-CASMI26-molecule-id-mass-spectra
mkdir -p "$OUT"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMBA_NUM_THREADS=4 PYTHONIOENCODING=utf-8
rm -rf /kaggle/working/isolayer_work
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv,noheader -l 2 > "$OUT/gpu_trace.csv" 2>&1 &
TRACE=$!
T0=$(date +%s.%N)
( cd /kaggle/working && taskset -c 0-3 "$PY" -B "$RUN" --sub "$SUB" --test "$COMP/test.parquet" \
    --train /kaggle/input/absent/train.parquet --out "$OUT/submission_isolayer.csv" --audit "$OUT/isolayer_audit.json" \
    --assets /kaggle/input/casmi26-isolayer --work /kaggle/working/isolayer_work --reuse-work /kaggle/working/work \
    --deadline $(( $(date +%s) + DMIN * 60 )) --device "$DEV" --workers 4 --dump "$OUT/isolayer_dump.parquet" ) \
    > "$OUT/runner.log" 2>&1
RC=$?
T1=$(date +%s.%N)
kill $TRACE 2>/dev/null
cp "$SUB" "$OUT/submission_pre_isolayer.csv"
"$PY" - "$OUT" "$RC" "$T0" "$T1" "$DEV" "$TAG" <<'EOF'
import json, sys, platform, subprocess
from pathlib import Path
out, rc, t0, t1, dev, tag = Path(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]), sys.argv[5], sys.argv[6]
import numpy, pandas, numba, lightgbm, rdkit, pyarrow, torch
peak = 0
for ln in (out / 'gpu_trace.csv').read_text().splitlines():
    try:
        peak = max(peak, int(ln.split(',')[1].strip().split()[0]))
    except Exception:
        pass
cpu = ''
try:
    cpu = [l.split(':', 1)[1].strip() for l in open('/proc/cpuinfo') if l.startswith('model name')][0]
except Exception:
    pass
rec = dict(tag=tag, device_requested=dev, returncode=rc, wall_s=round(t1 - t0, 1), gpu_mem_used_peak_mib=peak,
           gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, cpu_model=cpu, threads=4,
           python=platform.python_version(),
           versions={m.__name__: m.__version__ for m in (numpy, pandas, numba, lightgbm, rdkit, pyarrow, torch)})
ap = out / 'isolayer_audit.json'
if ap.is_file():
    rec['audit'] = json.loads(ap.read_text())
(out / 'run_summary.json').write_text(json.dumps(rec, indent=1, default=str))
print('RUN', tag, json.dumps({k: rec.get(k) for k in ('returncode', 'wall_s', 'gpu_mem_used_peak_mib')}),
      json.dumps((rec.get('audit') or {}).get('engine')), (rec.get('audit') or {}).get('status'), flush=True)
EOF
