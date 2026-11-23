#!/bin/bash
# FRIGID-BENCH addendum C, gated version: the generation starts only when the FRIGID setup has finished AND the ICEBERG
# evaluation jobs have released the GPU (three jobs at once do not fit in 24 GB next to the training).
#   bash frigid_mistft_gated.sh            (replaces a running frigid_mistft_run.sh; its setup child keeps running)
for p in $(pgrep -f '^bash /workspace/frigid_in/frigid_mistft_run.sh'); do kill "$p" 2>/dev/null; done
IN=/workspace/frigid_in
echo "gated chain started $(date -u +%H:%M:%S)"
while pgrep -f '^bash /workspace/frigid_in/setup_frigid.sh' > /dev/null; do sleep 10; done
grep -q FRIGID_SETUP_DONE /workspace/logs/frigid_setup.log || bash $IN/setup_frigid.sh > /workspace/logs/frigid_setup.log 2>&1
grep -E "env ok|archive bytes|setup seconds|FRIGID_SETUP_DONE" /workspace/logs/frigid_setup.log | cut -c1-200
if grep -q FRIGID_SETUP_DONE /workspace/logs/frigid_setup.log && [ -f /workspace/frigid/frigid_pretrained_checkpoints/DLM.ckpt ]; then
  PY=/workspace/frigid/env/bin/python
  [ -f /workspace/frigid/io/len.joblib ] || $PY $IN/fit_len.py $IN/len_train_smiles.txt /workspace/frigid/io/len.joblib > /workspace/logs/frigid_len.log 2>&1
  tail -n 2 /workspace/logs/frigid_len.log | cut -c1-200
  while ! grep -q EVAL_DONE /workspace/logs/eval.log 2>/dev/null; do sleep 30; done
  echo "GPU released by the evaluation jobs: generation starts $(date -u +%H:%M:%S)"
  $PY $IN/frigid_gen.py --inp $IN/gen_in_mistft.parquet --out /workspace/frigid/io/gen_out_mistft.jsonl --n 64 --batch 32 \
    --len-model /workspace/frigid/io/len.joblib > /workspace/logs/frigid_gen_mistft.log 2>&1
  echo "generation exit $? | $(tail -n 1 /workspace/logs/frigid_gen_mistft.log | cut -c1-120)"
else
  tail -n 15 /workspace/logs/frigid_setup.log | cut -c1-200
  echo SETUP_FAILED
fi
echo "FRIGID_CHAIN_END $(date -u +%H:%M:%S)"
