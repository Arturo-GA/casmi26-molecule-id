#!/bin/bash
# EXP100 on the pod: execute the replay notebooks inside the Kaggle image as the local replay does (Batch run, panel
# rerun forced by the notebook's first cell), one after the other, detached from ssh (nohup).
# Each run's /kaggle/working is moved to /root/run/w_<tag>; progress tail in /tmp/pub (logs only).
set -u
R=/root/run
export KAGGLE_KERNEL_RUN_TYPE=Batch KAGGLE_IS_COMPETITION_RERUN=
( while true; do for f in $R/run_*.log; do tail -c 3000 "$f" > /tmp/pub/$(basename "$f" .log)_tail.txt 2>/dev/null; done
  nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader > /tmp/pub/gpu.txt; sleep 60; done ) &
for tag in base novt; do
  nb=$R/run100.ipynb; [ "$tag" = novt ] && nb=$R/run100_novt.ipynb
  rm -rf /kaggle/working; mkdir -p /kaggle/working /kaggle/tmp; cd /kaggle/working
  date -u > /tmp/pub/start_$tag.txt
  timeout 7h jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 \
    --output $R/executed_$tag.ipynb $nb > $R/run_$tag.log 2>&1
  echo "exit=$?" >> $R/run_$tag.log
  cd /; rm -rf $R/w_$tag; mv /kaggle/working $R/w_$tag
  touch /tmp/pub/DONE_$tag
done
touch $R/DONE /tmp/pub/DONE
