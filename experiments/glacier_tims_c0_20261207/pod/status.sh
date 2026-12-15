#!/bin/bash
# C0: short progress report of the chain on the pod (markers, plan, MAGMa progress, training, scoring, GPU).
W=/workspace/c0
cd $W 2>/dev/null || { echo "no $W"; exit 0; }
echo "now $(date -u +%H:%M:%S) | markers: $(ls markers 2>/dev/null | tr '\n' ' ')"
tail -n 8 logs/chain.log 2>/dev/null
[ -f io/magma_plan.json ] && echo "plan: $(cat io/magma_plan.json)"
[ -f io/schedule.json ] && echo "schedule: $(cat io/schedule.json)"
for f in setup pilot magma forms; do
  [ -f logs/$f.log ] && echo "$f: $(tail -c 600 logs/$f.log | tr '\r' '\n' | grep -v '^[[:space:]]*$' | tail -n 1 | cut -c1-170)"
done
for A in smoke smoke_c A A2 AC AC2; do
  [ -f logs/train_$A.log ] || [ -d runs/$A ] || continue
  m=$(ls runs/$A/logs/version_*/metrics.csv 2>/dev/null | tail -n 1)
  echo "train $A: $( [ -n "$m" ] && echo "$(wc -l < $m) metric rows; last: $(tail -n 1 $m | cut -c1-120)") $(grep -o '\[c0\] done.*' logs/train_$A.log 2>/dev/null | cut -c1-170)"
  grep -iE 'error|traceback|out of memory|killed' logs/train_$A.log 2>/dev/null | tail -n 2 | cut -c1-200
done
for f in logs/score_*.log; do [ -f "$f" ] && echo "$(basename $f .log): $(tail -n 1 $f | cut -c1-160)"; done
echo "gpu $(nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader) | load $(cut -d' ' -f1-3 /proc/loadavg) | mem $(free -g | awk 'NR==2{print $3"/"$2" GB"}') | disk $(df -h /workspace | tail -1 | awk '{print $4}') free"
