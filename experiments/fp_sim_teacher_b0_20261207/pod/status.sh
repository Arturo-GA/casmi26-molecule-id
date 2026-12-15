#!/bin/bash
# B0: short progress report of the chain on the pod (markers, training curves, FRIGID progress, GPU).
W=/workspace/b0
cd $W 2>/dev/null || { echo "no $W"; exit 0; }
echo "now $(date -u +%H:%M:%S) | markers: $(ls markers 2>/dev/null | tr '\n' ' ')"
tail -n 6 logs/chain.log 2>/dev/null
for f in feat_real feat_sim; do [ -f logs/$f.log ] && echo "$f: $(grep -v Warning logs/$f.log | tail -n 1 | cut -c1-160)"; done
for A in smoke smoke_sim M M2 MS MSplus; do
  [ -f logs/train_$A.log ] || continue
  last=$(grep -E '^step' logs/train_$A.log | tail -n 1 | cut -c1-150)
  ev=$(grep -c '"tims_val"' logs/train_$A.log)
  echo "train $A: $last | evaluations $ev $(grep -o 'TRAIN_DONE.*' logs/train_$A.log)"
  grep -iE 'error|traceback' logs/train_$A.log | tail -n 2 | cut -c1-200
done
for f in io/gen_out_*.jsonl; do [ -f "$f" ] && echo "$(basename $f): $(wc -l < $f) rows | $(tail -n 1 logs/frigid_$(basename $f .jsonl | sed 's/gen_out_//').log 2>/dev/null | cut -c1-120)"; done
echo "gpu $(nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader) | load $(cut -d' ' -f1-3 /proc/loadavg) | disk $(df -h /workspace | tail -1 | awk '{print $4}') free"
