#!/bin/bash
# ICE-TIMS job queue, most informative first. Each line: JOB SET TOPN CKPT
cd /workspace
while read -r JOB SET TOPN CKPT; do
  [ -z "$JOB" ] && continue
  [ -f /workspace/out/$JOB/timing.json ] && continue
  echo "$(date -u +%H:%M:%S) start $JOB"
  bash /workspace/job.sh "$JOB" "$SET" "$TOPN" "$CKPT"
  tar -czf /workspace/results.tgz -C /workspace --exclude='work' out logs 2>/dev/null
done <<'EOF'
c24_n10_ft3 C24 10 tims_ft3
c_n10_ft3 C 10 tims_ft3
a_n25_ft3 A 25 tims_ft3
b_n25_ft3 B 25 tims_ft3
c_n25_ft3 C 25 tims_ft3
a_n25_ft2 A 25 tims_ft2
b_n25_ft2 B 25 tims_ft2
c_n25_ft2 C 25 tims_ft2
EOF
echo "$(date -u +%H:%M:%S) QUEUE_DONE"
