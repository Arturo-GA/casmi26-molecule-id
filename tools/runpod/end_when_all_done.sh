#!/bin/bash
# In-pod: when EVERY listed chain has written its end mark, bring the dead-man deadline forward to GRACE seconds later
# (time for the last pulls from the PC). Replaces any earlier end watcher of this pod.
#   nohup bash /workspace/end_when_all_done.sh 1500 "/workspace/logs/a.log|A_DONE" "/workspace/logs/b.log|B_END" > /workspace/logs/end_when_done.log 2>&1 < /dev/null &
# anchored pattern: an unanchored one also matches (and kills) the ssh shell whose command line launched this script
for p in $(pgrep -f '^bash /workspace/end_when'); do [ "$p" != "$$" ] && kill "$p" 2>/dev/null; done
GRACE=$1; shift
echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) waiting for: $*"
while true; do
  ok=1
  for spec in "$@"; do grep -q "${spec#*|}" "${spec%%|*}" 2>/dev/null || ok=0; done
  [ $ok = 1 ] && break
  sleep 60
done
new=$(( $(date +%s) + GRACE ))
cur=$(cat /workspace/DEADLINE 2>/dev/null | tr -cd '0-9')
if [ -z "$cur" ] || [ "$new" -lt "$cur" ]; then echo $new > /workspace/DEADLINE; fi
echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) every chain ended: this pod terminates itself at $(date -u -d @$(cat /workspace/DEADLINE) +%H:%M:%S) UTC"
