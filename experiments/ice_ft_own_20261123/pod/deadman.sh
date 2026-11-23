#!/bin/bash
# Safety net inside the pod: if this PC (where the guard lives) is off when the deadline passes, the pod removes itself
# with the pod-scoped tool RunPod preinstalls. It runs LATER than the local guard, so results are normally home first.
#   deadman.sh HOURS
H=${1:-13}
if command -v runpodctl >/dev/null 2>&1 && [ -n "$RUNPOD_POD_ID" ]; then
  nohup sh -c "sleep $(( H * 3600 )); runpodctl remove pod $RUNPOD_POD_ID" > /workspace/logs/deadman.log 2>&1 < /dev/null &
  echo "dead-man switch armed: the pod removes itself in $H h (pid $!)"
else
  echo "runpodctl or RUNPOD_POD_ID missing: no dead-man switch"
fi
