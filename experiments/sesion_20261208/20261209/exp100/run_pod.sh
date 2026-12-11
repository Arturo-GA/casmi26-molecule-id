#!/bin/bash
# EXP100 on the pod: execute run100.ipynb inside the Kaggle image as the local replay does (Batch run, panel rerun forced
# by the notebook's first cell). Detached from ssh (nohup). Outputs copied to /root/run/out; progress tail in /tmp/pub.
set -u
R=/root/run
mkdir -p /kaggle/working /kaggle/tmp $R/out
cd /kaggle/working
export KAGGLE_KERNEL_RUN_TYPE=Batch KAGGLE_IS_COMPETITION_RERUN=
( while true; do tail -c 4000 $R/run.log > /tmp/pub/run_tail.txt 2>/dev/null; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader > /tmp/pub/gpu.txt; sleep 60; done ) &
timeout 11h jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 \
  --output $R/executed.ipynb $R/run100.ipynb > $R/run.log 2>&1
echo "exit=$?" >> $R/run.log
cp /kaggle/working/*.csv /kaggle/working/*.json /kaggle/working/*.pkl $R/out/ 2>/dev/null
for d in /kaggle/working/layer_*; do [ -d "$d" ] && cp -r "$d" $R/out/; done
tail -c 4000 $R/run.log > /tmp/pub/run_tail.txt
touch $R/DONE /tmp/pub/DONE
