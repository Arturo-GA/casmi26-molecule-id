#!/bin/bash
# MIST-FT: bit probabilities of each checkpoint for the held-out molecules (true formula) and for every candidate
# formula of the bench lists. CPU featurisation, GPU-free inference (the trainer may be using the GPU).
cd /workspace/mist
for ARM in ${ARMS:-Z M T}; do
  case $ARM in
    Z) CK=ckpt/mist_msg_aug.ckpt ;;
    *) CK=runs/$ARM/best.ckpt ;;
  esac
  [ -f $CK ] || { echo "no checkpoint for arm $ARM"; continue; }
  for S in H A B C E; do
    OUT=io/fp_${S}_$ARM.npz
    [ -f $OUT ] && continue
    if [ $S = H ]; then SP=in/I_test.parquet; FM=in/mist_formulas.parquet; else SP=in/${S}_test.parquet; FM=in/mist_forms_$S.parquet; fi
    CUDA_VISIBLE_DEVICES="" python mist_fp.py --spectra $SP --formulas $FM --ckpt $CK --out $OUT --workers ${WORKERS:-32} --threads 24 --no-merged \
      > /workspace/logs/fp_${S}_$ARM.log 2>&1
    echo "$S $ARM: $(grep -E 'formula rows|MIST_FP_DONE' /workspace/logs/fp_${S}_$ARM.log | cut -c1-200 | tr '\n' ' ')"
  done
done
ls -la io/*.npz | awk '{print $5, $9}'
