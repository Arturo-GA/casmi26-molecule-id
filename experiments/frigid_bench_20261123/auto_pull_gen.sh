#!/bin/bash
# Local loop (this PC): every 10 minutes bring home the generator output of addendum C (restartable JSONL, so a partial
# copy is already useful) and the archive of the ICEBERG evaluation jobs, until the chain reports its end or the pod is
# gone.   bash experiments/frigid_bench_20261123/auto_pull_gen.sh [POD_NAME]
cd "/c/Kaggle/CASMI 2026" || exit 1
export MSYS_NO_PATHCONV=1 MSYS2_ARG_CONV_EXCL="*"      # Git Bash must not rewrite the remote /workspace paths
NAME=${1:-casmi-iceft1}
OUT=experiments/frigid_bench_20261123/results
EV=experiments/ice_ft_own_20261123/results/eval
T=tools/runpod/transport.ps1
for i in $(seq 1 40); do
  powershell -NoProfile -ExecutionPolicy Bypass -File "$T" run -Name "$NAME" -Remote "tail -n 1 /workspace/logs/frigid_gen_mistft.log 2>/dev/null | cut -c1-120; tail -n 2 /workspace/logs/frigid_chain.log | cut -c1-160; grep -E 'job|EVAL_DONE' /workspace/logs/eval.log | tail -n 3 | cut -c1-120" > "$OUT/gen_mistft_status.txt" 2>&1
  if powershell -NoProfile -ExecutionPolicy Bypass -File "$T" pull -Name "$NAME" -Remote /workspace/frigid/io/gen_out_mistft.jsonl -Local "$OUT/gen_out_mistft.jsonl.tmp" >> "$OUT/gen_mistft_pull.log" 2>&1; then
    mv -f "$OUT/gen_out_mistft.jsonl.tmp" "$OUT/gen_out_mistft.jsonl"
  fi
  if powershell -NoProfile -ExecutionPolicy Bypass -File "$T" pull -Name "$NAME" -Remote /workspace/eval_results.tgz -Local "$EV/eval_results_own.tgz.tmp" >> "$OUT/gen_mistft_pull.log" 2>&1; then
    mv -f "$EV/eval_results_own.tgz.tmp" "$EV/eval_results_own.tgz"
  fi
  echo "$(date -u +%H:%M) | $(head -n 1 "$OUT/gen_mistft_status.txt" | cut -c1-90) | rows at home $(wc -l < "$OUT/gen_out_mistft.jsonl" 2>/dev/null)" >> "$OUT/gen_mistft_pull.log"
  if grep -q "FRIGID_CHAIN_END\|pod not found\|No receipt" "$OUT/gen_mistft_status.txt"; then break; fi
  sleep 600
done
echo "auto_pull_gen finished at $(date -u +%H:%M:%S)"; tail -n 3 "$OUT/gen_mistft_pull.log"
