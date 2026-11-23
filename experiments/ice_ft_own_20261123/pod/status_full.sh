#!/bin/bash
# ICE-FT: progress report of the chain that is running; also copies the newest best checkpoint to a fixed path.
cd /workspace/work
echo "now $(date -u +%H:%M:%S)"
LOG=/workspace/logs/full_mix.log; [ -f $LOG ] || LOG=/workspace/logs/full.log
grep -v "SyntaxWarning\|colli_eng" $LOG | cut -c1-220 | tail -n 14
echo "--- generator parts done: enveda $(ls results/tims_e180/preds_p*/DONE 2>/dev/null | wc -l) of 12, library $(ls results/tims_mix/preds_lib*/DONE 2>/dev/null | wc -l) of 8"
L=$(ls -t /workspace/logs/train_run*.log 2>/dev/null | head -n 1)
if [ -n "$L" ]; then
  echo "--- $L"
  grep -o "Epoch [0-9]*, step [0-9]*-- val_loss : [0-9.]*" "$L" | awk '!s[$0]++' | tail -n 8
  tr '\r' '\n' < "$L" | grep -o "Epoch [0-9]*: *[0-9]*%.\{0,60\}" | tail -n 1
  grep -i -E "error|Traceback|out of memory" "$L" | tail -n 3 | cut -c1-200
fi
B=$(find results -name "best*.ckpt" -printf "%T@ %p\n" 2>/dev/null | sort -n | tail -n 1 | cut -d' ' -f2)
if [ -n "$B" ]; then cp "$B" /workspace/latest_best.ckpt; echo "--- best checkpoint: $B ($(stat -c %s "$B") bytes, $(date -u -r "$B" +%H:%M:%S))"; fi
echo "--- gpu $(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader) | load $(cut -d' ' -f1-3 /proc/loadavg) | disk $(df -h /workspace | tail -1 | awk '{print $4}') free"
tail -n 2 $LOG | grep -o "FULL_DONE\|STAGE[0-9]_FAILED"
