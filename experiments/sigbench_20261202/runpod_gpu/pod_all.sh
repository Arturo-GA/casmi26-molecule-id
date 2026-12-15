#!/bin/bash
# Sequential runs of the GPU check (sigbench_20261202, Enmienda 21). G40, G40b (repeat: GPU determinism) and G400 use the cell's default device
# ('auto': CUDA when more than 2 GB are free); C40 forces the CPU on the same pod. C400 runs only if the pod still has
# time before its self-delete deadline (passed as $1, epoch seconds). A DONE marker closes the batch.
set -uo pipefail
DEADLINE=${1:-0}
G=/root/gpucheck
O=/kaggle/working/gpucheck
mkdir -p $O
echo "start $(date -u +%FT%TZ)" > $O/batch.log
bash $G/pod_run.sh G40 auto $G/inputs/sub40_pre.csv 40 >> $O/batch.log 2>&1
bash $G/pod_run.sh C40 cpu $G/inputs/sub40_pre.csv 40 >> $O/batch.log 2>&1
bash $G/pod_run.sh G40b auto $G/inputs/sub40_pre.csv 40 >> $O/batch.log 2>&1
bash $G/pod_run.sh G400 auto $G/inputs/sub400_pre.csv 60 >> $O/batch.log 2>&1
left=$(( DEADLINE - $(date +%s) ))
if [ "$left" -gt 3600 ]; then
  bash $G/pod_run.sh C400 cpu $G/inputs/sub400_pre.csv 45 >> $O/batch.log 2>&1
else
  echo "C400 skipped: ${left}s left before the pod deadline" >> $O/batch.log
fi
cd $O && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS
echo "done $(date -u +%FT%TZ)" >> $O/batch.log
touch $O/DONE
