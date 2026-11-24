#!/bin/bash
# GEN-INSERT pod: change the ORDER of the jobs without touching the running chain's script. The chain runs
# R -> R256 -> E; the timsTOF lists (E) decide more than the sample-scaling arm, so R256 is postponed:
#   1. the old waiter for the last job is replaced by this one;
#   2. when the chain starts R256 its generators are stopped at once (their output is restartable), so the chain moves
#      on to E;
#   3. after the chain ends: R256 (resumed), then H256 (protocol addendum 2) if at least MIN_LEFT seconds remain.
# Always ends with the line ALL_END in gins_extra.log.
#   K=3 setsid nohup bash /workspace/gins_in/reorder.sh >> /workspace/logs/gins_extra.log 2>&1 < /dev/null &
IN=/workspace/gins_in
IO=/workspace/frigid/io
K=${K:-3}
MIN_LEFT=${MIN_LEFT:-2400}
PY=/workspace/frigid/env/bin/python
for p in $(pgrep -f '^bash /workspace/gins_in/run_extra.sh'); do kill "$p" 2>/dev/null; done
echo "reorder armed $(date -u +%H:%M:%S)"
until grep -q "JOB_START R256\|GINS_CHAIN_END" /workspace/logs/gins_chain.log 2>/dev/null; do sleep 5; done
if ! grep -q "GINS_CHAIN_END" /workspace/logs/gins_chain.log; then
  sleep 3
  for p in $(pgrep -f 'frigid_gen2.py --inp /workspace/gins_in/gen_in_R256.parquet'); do kill "$p" 2>/dev/null; done
  echo "R256 postponed $(date -u +%H:%M:%S) | rows kept $(cat $IO/gen_out_R256_*.jsonl 2>/dev/null | wc -l)"
fi
until grep -q "GINS_CHAIN_END" /workspace/logs/gins_chain.log 2>/dev/null; do sleep 20; done
echo "main chain ended $(date -u +%H:%M:%S)"
if grep -q SETUP_FAILED /workspace/logs/gins_chain.log; then
  echo "setup failed: nothing to do"
else
  for job in R256 H256; do
    left=$(( $(cat /workspace/DEADLINE) - $(date +%s) ))
    if [ "$left" -lt "$MIN_LEFT" ]; then echo "$job skipped: $left s left"; continue; fi
    echo "JOB_START $job n=256 K=$K $(date -u +%H:%M:%S)"
    for i in $(seq 0 $((K - 1))); do
      $PY $IN/frigid_gen2.py --inp $IN/gen_in_$job.parquet --out $IO/gen_out_${job}_$i.jsonl --n 256 --batch 32 --len-model $IO/len.joblib \
        --shard $i --of $K > /workspace/logs/gen_${job}_$i.log 2>&1 &
    done
    wait
    echo "JOB_DONE $job $(date -u +%H:%M:%S) | rows $(cat $IO/gen_out_${job}_*.jsonl 2>/dev/null | wc -l)"
  done
fi
echo "ALL_END $(date -u +%H:%M:%S)"
