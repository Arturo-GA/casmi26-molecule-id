#!/bin/bash
# MIST-FT: short progress report of the chain (stages, training curve of each arm, GPU, the ICEBERG training alongside).
echo "now $(date -u +%H:%M:%S)"
grep -E "^===|FAILED|MISTFT_DONE|^[HABCE] [ZMT]:" /workspace/logs/mistft_run.log | cut -c1-230
for A in M T; do
  [ -f /workspace/mist/runs/$A/log.jsonl ] || continue
  echo "--- arm $A: $(grep -E '^step' /workspace/logs/train_$A.log | tail -n 1)"
  python - "$A" <<'EOF'
import json, sys
for l in open(f'/workspace/mist/runs/{sys.argv[1]}/log.jsonl'):
    r = json.loads(l)
    print(f"  step {r['step']:6d} {r['seconds']:5d} s | " + ' | '.join(f"{k} loss {v['loss']:.4f} tani {v['tani']:.4f}" for k, v in r.items() if isinstance(v, dict)))
EOF
done
echo "--- gpu $(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader) | load $(cut -d' ' -f1-3 /proc/loadavg)"
echo "--- ICEBERG: $(grep -o 'Epoch [0-9]*, step [0-9]*-- val_loss : [0-9.]*' /workspace/logs/train_run1.log | awk '!s[$0]++' | tail -n 1) | $(tr '\r' '\n' < /workspace/logs/train_run1.log | grep -o 'Epoch [0-9]*: *[0-9]*%.\{0,45\}' | tail -n 1)"
ls /workspace/mist/io/*.npz 2>/dev/null | wc -l | awk '{print "--- fingerprint files ready: " $1}'
