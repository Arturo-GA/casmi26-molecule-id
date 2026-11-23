#!/bin/bash
# Restart the in-pod dead-man switch with the current /workspace/deadman.sh and print its state.
# (Run as a file: a pattern typed on the ssh command line would also match that command's own shell.)
for p in $(pgrep -f 'workspace/deadman.sh'); do [ "$p" != "$$" ] && kill "$p" 2>/dev/null; done
sleep 1
nohup bash /workspace/deadman.sh > /workspace/logs/deadman.log 2>&1 < /dev/null &
sleep 2
cat /workspace/logs/deadman.log
echo "processes: $(pgrep -fc 'workspace/deadman.sh') | deadline $(date -u -d @$(cat /workspace/DEADLINE) +%Y-%m-%dT%H:%M:%SZ) | now $(date -u +%H:%M:%S)"
