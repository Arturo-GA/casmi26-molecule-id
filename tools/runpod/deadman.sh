#!/bin/bash
# In-pod dead-man switch: the pod terminates ITSELF at the deadline, so its end does not depend on the network of the
# PC that rented it (the local guard stays as the first line). Start it detached right after the pod is up:
#   nohup bash /workspace/deadman.sh > /workspace/logs/deadman.log 2>&1 < /dev/null &
# Deadline = UTC epoch seconds in /workspace/DEADLINE (rewrite the file to extend or to end now).
# It calls the provider's GraphQL endpoint with the pod-scoped identity of the container's first process (checked
# 2026-11-23: that identity can read its own pod there; `runpodctl` with it answers "Unauthorized"). Values are read
# into this process only: never printed, never written.
mkdir -p /workspace/logs
while IFS= read -r -d '' kv; do
  case "$kv" in RUNPOD_API_KEY=*|RUNPOD_POD_ID=*) export "$kv" ;; esac
done < /proc/1/environ
[ -n "$RUNPOD_API_KEY" ] && [ -n "$RUNPOD_POD_ID" ] || { echo "identity variables missing: the switch cannot work"; exit 1; }
echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) armed for pod $RUNPOD_POD_ID"
while true; do
  now=$(date +%s)
  dl=$(cat /workspace/DEADLINE 2>/dev/null | tr -cd '0-9')
  if [ -n "$dl" ] && [ "$now" -ge "$dl" ]; then
    echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) deadline reached: terminating this pod"
    Q="{\"query\":\"mutation { podTerminate(input: {podId: \\\"$RUNPOD_POD_ID\\\"}) }\"}"
    R=$(curl -s -m 30 -o /tmp/dm.json -w "%{http_code}" -H "Content-Type: application/json" -H "Authorization: Bearer $RUNPOD_API_KEY" -d "$Q" https://api.runpod.io/graphql)
    echo "HTTP $R | $(sed -e "s/$RUNPOD_API_KEY/[redacted]/g" /tmp/dm.json 2>/dev/null | cut -c1-200)"
    sleep 60
  fi
  sleep 30
done
