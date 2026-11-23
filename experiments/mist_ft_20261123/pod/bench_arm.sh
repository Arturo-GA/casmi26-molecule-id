#!/bin/bash
# MIST-FT: fingerprints of every bench for ONE checkpoint.   bash bench_arm.sh ARM CHECKPOINT
# H = held-out molecules with the true formula; A, B, C, E = lists, one reading per candidate formula. CPU only.
cd /workspace/mist
ARM=$1; CK=$2
[ -f "$CK" ] || { echo "no checkpoint $CK"; exit 1; }
for S in ${SETS:-H A B C E}; do
  OUT=io/fp_${S}_$ARM.npz
  [ -f $OUT ] && continue
  if [ $S = H ]; then SP=in/I_test.parquet; FM=in/mist_formulas.parquet; else SP=in/${S}_test.parquet; FM=in/mist_forms_$S.parquet; fi
  CUDA_VISIBLE_DEVICES="" python mist_fp.py --spectra $SP --formulas $FM --ckpt $CK --out $OUT --workers ${WORKERS:-48} --threads 24 --no-merged > /workspace/logs/fp_${S}_$ARM.log 2>&1
  echo "$S $ARM: $(grep -E 'formula rows|MIST_FP_DONE' /workspace/logs/fp_${S}_$ARM.log | cut -c1-120 | tr '\n' ' ')"
done
echo "BENCH_ARM_DONE $ARM"
