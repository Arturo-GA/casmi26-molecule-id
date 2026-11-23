#!/bin/bash
# FRIGID-BENCH / MIST: fingerprint probabilities of both public checkpoints for the held-out molecules (CPU only).
PY=/workspace/frigid/env/bin/python
cd /workspace/mist
for c in mist_msg_aug mist_canopus_aug; do
  while [ ! -s ckpt/$c.ckpt ] || pgrep -f "curl.*$c.ckpt" > /dev/null; do sleep 5; done
  for ppm in ${PPMS:-20}; do
    [ -f io/${c}_ppm$ppm.npz ] && continue
    CUDA_VISIBLE_DEVICES="" $PY /workspace/mist/mist_fp.py --spectra /workspace/in/I_test.parquet --formulas io/mist_formulas.parquet \
      --ckpt ckpt/$c.ckpt --out io/${c}_ppm$ppm.npz --ppm $ppm --threads 48 > /workspace/logs/mist_fp_${c}_ppm$ppm.log 2>&1
    tail -n 4 /workspace/logs/mist_fp_${c}_ppm$ppm.log | cut -c1-400
  done
done
echo MIST_RUN_DONE
