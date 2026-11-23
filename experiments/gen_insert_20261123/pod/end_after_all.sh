#!/bin/bash
# GEN-INSERT pod: once every job has ended (line ALL_END), bring the pod's own deadline forward to 25 minutes later,
# so an idle pod does not wait for the original deadline. The PC pulls the output every 10 minutes and normally
# terminates the pod before that; this is the fallback. Never moves the deadline later.
#   setsid nohup bash /workspace/gins_in/end_after_all.sh > /workspace/logs/end_after_all.log 2>&1 < /dev/null &
until grep -q "ALL_END" /workspace/logs/gins_extra.log 2>/dev/null; do sleep 30; done
new=$(( $(date +%s) + 1500 ))
old=$(cat /workspace/DEADLINE 2>/dev/null | tr -cd '0-9')
if [ -z "$old" ] || [ "$new" -lt "$old" ]; then
  echo "$new" > /workspace/DEADLINE
  echo "all jobs ended $(date -u +%H:%M:%S): deadline moved to $(date -u -d @$new +%H:%M:%S)"
else
  echo "all jobs ended $(date -u +%H:%M:%S): the deadline $(date -u -d @$old +%H:%M:%S) is already sooner"
fi
