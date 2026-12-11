#!/bin/bash
# EXP100c: after run_pod.sh (base, then novt = VT undone + STRAT off) finishes, run the 0.532 replay with STRAT off,
# then the analysis. Detached (nohup); results stay in /root/run (w_*, ana/) and /tmp/pub (ana.txt, served on 8000).
set -u
R=/root/run
export KAGGLE_KERNEL_RUN_TYPE=Batch KAGGLE_IS_COMPETITION_RERUN=
while [ ! -f $R/DONE ]; do sleep 60; done
python3 $R/pod2/ana_pod.py > $R/ana_partial.log 2>&1; cp $R/ana_partial.log /tmp/pub/ 2>/dev/null
tag=nostrat
rm -rf /kaggle/working; mkdir -p /kaggle/working /kaggle/tmp; cd /kaggle/working
date -u > /tmp/pub/start_$tag.txt
timeout 6h jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 \
  --output $R/executed_$tag.ipynb $R/pod2/run100_nostrat.ipynb > $R/run_$tag.log 2>&1
echo "exit=$?" >> $R/run_$tag.log
cd /; rm -rf $R/w_$tag; mv /kaggle/working $R/w_$tag
touch /tmp/pub/DONE_$tag
timeout 1h python3 $R/pod2/ana_pod.py > $R/ana.log 2>&1
cp $R/ana.log /tmp/pub/ 2>/dev/null
touch $R/DONE2 /tmp/pub/DONE2
