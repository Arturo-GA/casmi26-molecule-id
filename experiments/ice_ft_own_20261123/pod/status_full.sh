#!/bin/bash
# ICE-FT full run: progress report; also copies the newest best checkpoint to a fixed path so it can be pulled.
cd /workspace/work
echo "now $(date -u +%H:%M:%S)"
grep -v "SyntaxWarning\|colli_eng" /workspace/logs/full.log | cut -c1-220 | tail -n 14
echo "--- generator parts done: $(ls results/tims_e180/preds_p*/DONE 2>/dev/null | wc -l)"
L=$(ls -t /workspace/logs/train_run*.log 2>/dev/null | head -n 1)
if [ -n "$L" ]; then
  echo "--- $L"
  grep -o "Epoch [0-9]*, step [0-9]*-- val_loss : [0-9.]*" "$L" | awk '!s[$0]++' | tail -n 8
  tr '\r' '\n' < "$L" | grep -o "Epoch [0-9]*: *[0-9]*%.\{0,60\}" | tail -n 1
  grep -i -E "error|Traceback|out of memory" "$L" | tail -n 3 | cut -c1-200
fi
B=$(ls -t results/tims_e180/run*/ckpt/*/best.ckpt results/tims_e180/run*/best.ckpt 2>/dev/null | head -n 1)
[ -z "$B" ] && B=$(find results/tims_e180 -name "best*.ckpt" -printf "%T@ %p\n" 2>/dev/null | sort -n | tail -n 1 | cut -d' ' -f2)
if [ -n "$B" ]; then cp "$B" /workspace/latest_best.ckpt; echo "--- best checkpoint: $B ($(stat -c %s "$B") bytes, $(date -u -r "$B" +%H:%M:%S))"; fi
echo "--- gpu $(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader) | load $(cut -d' ' -f1-3 /proc/loadavg) | disk $(df -h /workspace | tail -1 | awk '{print $4}') free"
