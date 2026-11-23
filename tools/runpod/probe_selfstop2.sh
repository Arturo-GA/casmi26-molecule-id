#!/bin/bash
# Non-destructive check of the in-pod identity the dead-man switch relies on: can the pod read ITSELF with it?
# The tool wants its key in its own config file inside the pod; the pod-scoped key of the container's first process
# is handed to it there (never printed, never leaves the pod). Prints only the pod's own status line and exit codes.
while IFS= read -r -d '' kv; do
  case "$kv" in RUNPOD_API_KEY=*|RUNPOD_POD_ID=*) export "$kv" ;; esac
done < /proc/1/environ
[ -n "$RUNPOD_API_KEY" ] && [ -n "$RUNPOD_POD_ID" ] || { echo "identity variables missing"; exit 1; }
runpodctl config --apiKey "$RUNPOD_API_KEY" > /dev/null 2>&1
echo "config written: exit $?"
runpodctl get pod "$RUNPOD_POD_ID" 2>&1 | sed -e "s/$RUNPOD_API_KEY/[redacted]/g" | head -n 3 | cut -c1-160
echo "exit code of the read: ${PIPESTATUS[0]}"
echo "dead-man processes: $(pgrep -fc 'deadman.sh') | deadline $(date -u -d @$(cat /workspace/DEADLINE) +%Y-%m-%dT%H:%M:%SZ)"
