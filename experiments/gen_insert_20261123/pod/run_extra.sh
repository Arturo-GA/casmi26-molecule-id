#!/bin/bash
# GEN-INSERT pod, last job (protocol addendum 2): after the main chain reports its end, the timsTOF sample-scaling
# rows (H256: 256 samples). Skipped when less than MIN_LEFT seconds remain before the pod's own deadline.
# Always ends with the line ALL_END.
#   K=3 setsid nohup bash /workspace/gins_in/run_extra.sh > /workspace/logs/gins_extra.log 2>&1 < /dev/null &
IN=/workspace/gins_in
IO=/workspace/frigid/io
K=${K:-3}
MIN_LEFT=${MIN_LEFT:-3600}
PY=/workspace/frigid/env/bin/python
until grep -q "GINS_CHAIN_END" /workspace/logs/gins_chain.log 2>/dev/null; do sleep 20; done
left=$(( $(cat /workspace/DEADLINE) - $(date +%s) ))
echo "main chain ended; $left s before the deadline $(date -u +%H:%M:%S)"
if grep -q SETUP_FAILED /workspace/logs/gins_chain.log; then
  echo "setup failed: nothing to do"
elif [ "$left" -lt "$MIN_LEFT" ]; then
  echo "H256 skipped: not enough time left"
else
  echo "JOB_START H256 n=256 K=$K $(date -u +%H:%M:%S)"
  for i in $(seq 0 $((K - 1))); do
    $PY $IN/frigid_gen2.py --inp $IN/gen_in_H256.parquet --out $IO/gen_out_H256_$i.jsonl --n 256 --batch 32 --len-model $IO/len.joblib \
      --shard $i --of $K > /workspace/logs/gen_H256_$i.log 2>&1 &
  done
  wait
  echo "JOB_DONE H256 $(date -u +%H:%M:%S) | rows $(cat $IO/gen_out_H256_*.jsonl 2>/dev/null | wc -l)"
fi
echo "ALL_END $(date -u +%H:%M:%S)"
