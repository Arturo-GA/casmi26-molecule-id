#!/bin/bash
# Local loop (this PC): every 20 minutes save the pod's progress report and, when it changes, the newest best
# checkpoint, so a finished or interrupted training is never lost with the pod. Stops when the chain reports the end
# or the pod is gone.   bash experiments/ice_ft_own_20261123/auto_pull.sh [POD_NAME]
cd "/c/Kaggle/CASMI 2026" || exit 1
# Git Bash rewrites arguments that look like absolute POSIX paths ("/workspace/x" -> "C:/Program Files/Git/workspace/x"):
# until 2026-11-23 16:35 UTC every checkpoint pull of this loop failed for that reason. Switch the rewriting off.
export MSYS_NO_PATHCONV=1 MSYS2_ARG_CONV_EXCL="*"
NAME=${1:-casmi-iceft1}
OUT=experiments/ice_ft_own_20261123/results/run1
mkdir -p "$OUT"
last=""
for i in $(seq 1 45); do
  powershell -NoProfile -ExecutionPolicy Bypass -File 'tools\runpod\transport.ps1' run -Name "$NAME" -Remote "bash /workspace/status_full.sh; tail -n 3 /workspace/logs/full.log" > "$OUT/status_latest.txt" 2>&1
  sig=$(grep "best checkpoint" "$OUT/status_latest.txt" | head -n 1)
  if [ -n "$sig" ] && [ "$sig" != "$last" ]; then
    if powershell -NoProfile -ExecutionPolicy Bypass -File 'tools\runpod\transport.ps1' pull -Name "$NAME" -Remote "/workspace/latest_best.ckpt" -Local "$OUT\\best_latest.ckpt" >> "$OUT/pull.log" 2>&1; then
      last="$sig"
      echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) pulled: $sig" >> "$OUT/pull.log"
    fi
  fi
  echo "$(date -u +%H:%M) | $(grep -o 'generator parts done: [0-9]*' "$OUT/status_latest.txt") | $(grep 'val_loss' "$OUT/status_latest.txt" | tail -n 1) | $(grep -o 'Epoch [0-9]*: *[0-9]*%' "$OUT/status_latest.txt" | tail -n 1)" >> "$OUT/auto_pull.log"
  if grep -q "FULL_DONE\|STAGE[0-9]_FAILED\|No receipt\|another name" "$OUT/status_latest.txt"; then break; fi
  sleep 1200
done
echo "auto_pull finished at $(date -u +%H:%M:%S)"; tail -n 3 "$OUT/auto_pull.log"; grep -a "FULL_DONE\|FAILED\|training exit" "$OUT/status_latest.txt" | tail -n 3
