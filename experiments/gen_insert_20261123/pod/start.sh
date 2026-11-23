#!/bin/bash
# GEN-INSERT: first command on the pod. Arms the pod's own dead-man switch (deadline given as UTC text) and starts the
# generation chain detached. Prints one screen; no secrets.
#   bash /workspace/gins_in/start.sh '2026-11-24 05:28:00' 3
mkdir -p /workspace/logs
date -u -d "$1" +%s > /workspace/DEADLINE
cp /workspace/gins_in/deadman.sh /workspace/deadman.sh
if ! pgrep -f '^bash /workspace/deadman.sh' > /dev/null; then
  setsid nohup bash /workspace/deadman.sh > /workspace/logs/deadman.log 2>&1 < /dev/null &
fi
if ! pgrep -f '^bash /workspace/gins_in/run_gen.sh' > /dev/null; then
  K=${2:-3} setsid nohup bash /workspace/gins_in/run_gen.sh > /workspace/logs/gins_chain.log 2>&1 < /dev/null &
fi
sleep 3
echo "deadline $(date -u -d @$(cat /workspace/DEADLINE) +%Y-%m-%dT%H:%M:%SZ) | deadman $(pgrep -f '^bash /workspace/deadman.sh' | wc -l) | chain $(pgrep -f '^bash /workspace/gins_in/run_gen.sh' | wc -l)"
head -n 2 /workspace/logs/deadman.log | cut -c1-80
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
nproc
