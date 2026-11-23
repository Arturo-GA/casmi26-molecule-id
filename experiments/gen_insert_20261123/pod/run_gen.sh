#!/bin/bash
# GEN-INSERT pod chain: FRIGID environment (the setup script of frigid_bench), token-length model, then the three
# generation jobs in order (R = panel R10b, R256 = sample-scaling arm, E = enveda-180 kit lists), each split over K
# parallel processes on the one GPU. Always ends with the line GINS_CHAIN_END so the end watcher can rely on it.
#   K=3 nohup bash /workspace/gins_in/run_gen.sh > /workspace/logs/gins_chain.log 2>&1 < /dev/null &
IN=/workspace/gins_in
IO=/workspace/frigid/io
K=${K:-3}
mkdir -p $IO /workspace/logs
bash $IN/setup_frigid.sh > /workspace/logs/frigid_setup.log 2>&1
grep -E "env ok|archive bytes|setup seconds|FRIGID_SETUP_DONE" /workspace/logs/frigid_setup.log | cut -c1-200
if grep -q FRIGID_SETUP_DONE /workspace/logs/frigid_setup.log && [ -f /workspace/frigid/frigid_pretrained_checkpoints/DLM.ckpt ]; then
  PY=/workspace/frigid/env/bin/python
  [ -f $IO/len.joblib ] || $PY $IN/fit_len.py $IN/len_train_smiles.txt $IO/len.joblib > /workspace/logs/frigid_len.log 2>&1
  tail -n 2 /workspace/logs/frigid_len.log | cut -c1-200
  for job in ${JOBS:-R R256 E}; do
    n=64
    [ "$job" = R256 ] && n=256
    echo "JOB_START $job n=$n K=$K $(date -u +%H:%M:%S)"
    for i in $(seq 0 $((K - 1))); do
      $PY $IN/frigid_gen2.py --inp $IN/gen_in_$job.parquet --out $IO/gen_out_${job}_$i.jsonl --n $n --batch 32 --len-model $IO/len.joblib \
        --shard $i --of $K > /workspace/logs/gen_${job}_$i.log 2>&1 &
    done
    wait
    echo "JOB_DONE $job $(date -u +%H:%M:%S) | rows $(cat $IO/gen_out_${job}_*.jsonl 2>/dev/null | wc -l)"
  done
else
  tail -n 15 /workspace/logs/frigid_setup.log | cut -c1-200
  echo SETUP_FAILED
fi
echo "GINS_CHAIN_END $(date -u +%H:%M:%S)"
