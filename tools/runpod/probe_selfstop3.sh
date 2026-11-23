#!/bin/bash
# Non-destructive: can the pod read ITSELF through the GraphQL endpoint with its pod-scoped identity?
# Prints the HTTP status and the pod's own id/status fields only; the identity is never printed.
while IFS= read -r -d '' kv; do
  case "$kv" in RUNPOD_API_KEY=*|RUNPOD_POD_ID=*) export "$kv" ;; esac
done < /proc/1/environ
Q="{\"query\":\"query { pod(input: {podId: \\\"$RUNPOD_POD_ID\\\"}) { id desiredStatus name } }\"}"
for mode in header param; do
  if [ $mode = header ]; then
    R=$(curl -s -m 20 -o /tmp/gq.json -w "%{http_code}" -H "Content-Type: application/json" -H "Authorization: Bearer $RUNPOD_API_KEY" -d "$Q" https://api.runpod.io/graphql)
  else
    R=$(curl -s -m 20 -o /tmp/gq.json -w "%{http_code}" -H "Content-Type: application/json" -d "$Q" "https://api.runpod.io/graphql?api_key=$RUNPOD_API_KEY")
  fi
  echo "$mode: HTTP $R | $(sed -e "s/$RUNPOD_API_KEY/[redacted]/g" /tmp/gq.json | cut -c1-200)"
done
R=$(curl -s -m 20 -o /tmp/rest.json -w "%{http_code}" -H "Authorization: Bearer $RUNPOD_API_KEY" "https://rest.runpod.io/v1/pods/$RUNPOD_POD_ID")
echo "rest v1: HTTP $R | $(sed -e "s/$RUNPOD_API_KEY/[redacted]/g" /tmp/rest.json | cut -c1-120)"
rm -f /tmp/gq.json /tmp/rest.json
