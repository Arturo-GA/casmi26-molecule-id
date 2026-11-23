#!/bin/bash
# GEN-INSERT, this PC: every 10 minutes bring home the generator output (restartable JSONL: a partial copy is already
# useful) until the chain reports its end or the pod is gone. Nothing is deleted on the pod.
#   bash experiments/gen_insert_20261123/auto_pull.sh [POD_NAME]
cd "/c/Kaggle/CASMI 2026" || exit 1
export MSYS_NO_PATHCONV=1 MSYS2_ARG_CONV_EXCL="*"      # Git Bash must not rewrite the remote /workspace paths
NAME=${1:-casmi-gins1}
OUT=experiments/gen_insert_20261123/results
T=tools/runpod/transport.ps1
mkdir -p "$OUT"
for i in $(seq 1 45); do
  powershell -NoProfile -ExecutionPolicy Bypass -File "$T" run -Name "$NAME" -Remote "bash /workspace/gins_in/status.sh; tail -n 3 /workspace/logs/gins_extra.log 2>/dev/null | cut -c1-160; cd /workspace/frigid/io 2>/dev/null && tar -czf /workspace/gins_out.tgz gen_out_*.jsonl 2>/dev/null; ls -la /workspace/gins_out.tgz 2>/dev/null | awk '{print \"archive bytes\", \$5}'" > "$OUT/pod_status.txt" 2>&1
  if grep -q "archive bytes" "$OUT/pod_status.txt" && powershell -NoProfile -ExecutionPolicy Bypass -File "$T" pull -Name "$NAME" -Remote /workspace/gins_out.tgz -Local "$OUT/gins_out.tgz.tmp" >> "$OUT/pull.log" 2>&1; then
    mv -f "$OUT/gins_out.tgz.tmp" "$OUT/gins_out.tgz" && tar -xzf "$OUT/gins_out.tgz" -C "$OUT"
  fi
  echo "$(date -u +%H:%M) | rows at home: R $(cat $OUT/gen_out_R_*.jsonl 2>/dev/null | wc -l) R256 $(cat $OUT/gen_out_R256_*.jsonl 2>/dev/null | wc -l) E $(cat $OUT/gen_out_E_*.jsonl 2>/dev/null | wc -l) H256 $(cat $OUT/gen_out_H256_*.jsonl 2>/dev/null | wc -l) | $(grep -E 'JOB_|GINS_CHAIN_END|SETUP_FAILED|ALL_END' "$OUT/pod_status.txt" | tail -n 1 | cut -c1-80)" >> "$OUT/pull.log"
  if grep -q "ALL_END\|SETUP_FAILED\|No receipt\|another name" "$OUT/pod_status.txt"; then break; fi
  sleep 600
done
echo "auto_pull finished at $(date -u +%H:%M:%S)"; tail -n 3 "$OUT/pull.log"
