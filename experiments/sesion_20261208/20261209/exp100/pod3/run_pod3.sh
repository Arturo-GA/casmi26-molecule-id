#!/bin/bash
# EXP101 P-10b on a pod: one replay of /root/run/run100_$1.ipynb (0.532 without VT and STRAT + one knob), nohup.
# Output: /root/run/w_$1 (pulled to the PC before the pod's self-delete timer fires). Progress in /tmp/pub.
set -u
T=$1; R=/root/run
export KAGGLE_KERNEL_RUN_TYPE=Batch KAGGLE_IS_COMPETITION_RERUN=
( while true; do tail -c 3000 $R/run_$T.log > /tmp/pub/run_tail.txt 2>/dev/null
  grep -E 'CELL [0-9]+ (START|DONE)' /kaggle/working/submission_pipeline.log 2>/dev/null | tail -1 > /tmp/pub/cell.txt; sleep 60; done ) &
rm -rf /kaggle/working; mkdir -p /kaggle/working /kaggle/tmp; cd /kaggle/working
date -u > /tmp/pub/start.txt
timeout 5h jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 \
  --output $R/executed_$T.ipynb $R/run100_$T.ipynb > $R/run_$T.log 2>&1
echo "exit=$?" >> $R/run_$T.log
cd /; rm -rf $R/w_$T; mv /kaggle/working $R/w_$T
touch $R/DONE /tmp/pub/DONE
