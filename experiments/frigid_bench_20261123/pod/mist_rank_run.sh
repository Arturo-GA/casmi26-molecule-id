#!/bin/bash
# FRIGID-BENCH / MIST as a voter: bit probabilities per molecule and candidate formula for each bench (CPU only).
PY=/workspace/frigid/env/bin/python
cd /workspace/mist
for S in ${SETS:-B C A E}; do
  for c in ${CKPTS:-mist_msg_aug mist_canopus_aug}; do
    [ -f io/rank_${S}_$c.npz ] && continue
    CUDA_VISIBLE_DEVICES="" $PY mist_fp.py --spectra /workspace/in/${S}_test.parquet --formulas io/mist_forms_$S.parquet --ckpt ckpt/$c.ckpt \
      --out io/rank_${S}_$c.npz --workers 40 --threads 48 --no-merged > /workspace/logs/mist_rank_${S}_$c.log 2>&1
    echo "$S $c: $(tail -n 3 /workspace/logs/mist_rank_${S}_$c.log | cut -c1-260 | tr '\n' ' ')"
  done
done
echo MIST_RANK_DONE
