#!/bin/bash
# In-pod: when a chain reports its end, bring the dead-man deadline forward to GRACE seconds later (time for the last
# pull from the PC), so an idle pod does not keep charging until the original deadline.
#   nohup bash /workspace/end_when_done.sh /workspace/logs/full_mix.log "FULL_DONE\|STAGE[0-9]_FAILED" 1800 > /workspace/logs/end_when_done.log 2>&1 < /dev/null &
LOG=$1; PATTERN=$2; GRACE=${3:-1800}
while ! grep -q "$PATTERN" "$LOG" 2>/dev/null; do sleep 60; done
new=$(( $(date +%s) + GRACE ))
cur=$(cat /workspace/DEADLINE 2>/dev/null | tr -cd '0-9')
if [ -z "$cur" ] || [ "$new" -lt "$cur" ]; then echo $new > /workspace/DEADLINE; fi
echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) chain ended: this pod terminates itself at $(date -u -d @$(cat /workspace/DEADLINE) +%H:%M:%S) UTC"
