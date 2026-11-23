#!/bin/bash
# Progress report of the ICE-TIMS queue.
echo "now $(date -u +%H:%M:%S)"
grep -v "^$" /workspace/logs/queue.log | tail -n 24
last=$(ls -t /workspace/logs/*_ft*.log 2>/dev/null | head -n 1)
echo "--- $last"
tail -n 5 "$last" | cut -c1-260
echo "--- gpu $(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader) | load $(cut -d' ' -f1-3 /proc/loadavg)"
ls -la /workspace/results.tgz 2>/dev/null | awk '{print "results.tgz", $5, "bytes"}'
