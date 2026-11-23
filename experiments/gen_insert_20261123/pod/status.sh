#!/bin/bash
# GEN-INSERT pod status: one screen, no secrets.
echo "now $(date -u +%H:%M:%S) UTC | deadline $(date -u -d @$(cat /workspace/DEADLINE 2>/dev/null || echo 0) +%H:%M:%S) | deadman $(pgrep -f '^bash /workspace/deadman.sh' | wc -l) | generators $(pgrep -f 'frigid_gen2.py' | wc -l)"
nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader 2>/dev/null
tail -n 6 /workspace/logs/gins_chain.log 2>/dev/null | cut -c1-200
for f in /workspace/frigid/io/gen_out_*.jsonl; do [ -f "$f" ] && echo "$(wc -l < $f) rows $(basename $f)"; done
for f in /workspace/logs/gen_*_0.log; do [ -f "$f" ] && echo "$(basename $f): $(tail -n 1 $f | cut -c1-160)"; done
df -h /workspace 2>/dev/null | tail -n 1 | awk '{print "disk used", $3, "of", $2}'
