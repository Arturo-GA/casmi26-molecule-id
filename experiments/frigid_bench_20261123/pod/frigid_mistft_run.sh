#!/bin/bash
# FRIGID-BENCH addendum C, on the pod that is already on: FRIGID environment, token-length model and generation from
# the MIST-FT fingerprints. Always ends with the line FRIGID_CHAIN_END so the pod's end watcher can rely on it.
IN=/workspace/frigid_in
mkdir -p /workspace/frigid/io /workspace/logs
bash $IN/setup_frigid.sh > /workspace/logs/frigid_setup.log 2>&1
grep -E "env ok|archive bytes|setup seconds|FRIGID_SETUP_DONE" /workspace/logs/frigid_setup.log | cut -c1-200
if grep -q FRIGID_SETUP_DONE /workspace/logs/frigid_setup.log && [ -f /workspace/frigid/frigid_pretrained_checkpoints/DLM.ckpt ]; then
  PY=/workspace/frigid/env/bin/python
  [ -f /workspace/frigid/io/len.joblib ] || $PY $IN/fit_len.py $IN/len_train_smiles.txt /workspace/frigid/io/len.joblib > /workspace/logs/frigid_len.log 2>&1
  tail -n 2 /workspace/logs/frigid_len.log | cut -c1-200
  $PY $IN/frigid_gen.py --inp $IN/gen_in_mistft.parquet --out /workspace/frigid/io/gen_out_mistft.jsonl --n 64 --batch 32 \
    --len-model /workspace/frigid/io/len.joblib > /workspace/logs/frigid_gen_mistft.log 2>&1
  echo "generation exit $? | $(tail -n 1 /workspace/logs/frigid_gen_mistft.log | cut -c1-120)"
else
  tail -n 15 /workspace/logs/frigid_setup.log | cut -c1-200
  echo SETUP_FAILED
fi
echo "FRIGID_CHAIN_END $(date -u +%H:%M:%S)"
