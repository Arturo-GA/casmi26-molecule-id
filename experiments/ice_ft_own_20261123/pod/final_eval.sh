#!/bin/bash
# ICE-FT: last job before the pod ends - the FINAL best checkpoint (epoch 13) on the isomer bench and on the
# natural-product panel lists. Moves the pod's own deadline to 21:18 UTC (the local guard acts at 21:21) and packs
# the training logs for the record.
date -u -d '2026-11-23 21:18:00' +%s > /workspace/DEADLINE
echo "pod deadline now $(date -u -d @$(cat /workspace/DEADLINE) +%H:%M:%S) UTC"
bash /workspace/status_full.sh > /dev/null 2>&1
cp /workspace/latest_best.ckpt /workspace/own13.ckpt
cp /workspace/mist/in/B_test.parquet /workspace/in/B_test.parquet
cp /workspace/mist/in/B_sub.csv /workspace/in/B_sub.csv
tar -czf /workspace/iceft_logs.tgz -C /workspace/logs full_mix.log train_run1.log attach_mix.log 2>/dev/null
ls -la /workspace/own13.ckpt /workspace/iceft_logs.tgz | awk '{print $5, $9}'
cd /workspace
PYTHONPATH=/workspace/site nohup bash /workspace/eval_sets.sh 'own13' 'I:31 B:25' > /workspace/logs/eval2.log 2>&1 < /dev/null &
sleep 2
echo "final evaluation started $(date -u +%H:%M:%S)"
