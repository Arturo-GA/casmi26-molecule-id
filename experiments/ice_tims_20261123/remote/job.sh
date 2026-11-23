#!/bin/bash
# One ICE job: job.sh JOB SET TOPN CKPT   (inputs /workspace/in/SET_test.parquet and SET_sub.csv)
JOB=$1; SET=$2; TOPN=$3; CKPT=$4
R=/workspace/ice/ice_tree
OUT=/workspace/out/$JOB
mkdir -p "$OUT"
t0=$(date +%s)
cd /workspace
CASMI_MAIN=$R/main ICE_TOPN=$TOPN ICE_WEIGHTS="0.25,0.5,1.0" ICE_CKPT=$CKPT ICE_DEBUG=1 \
  python $R/kag/ice_rerank.py /workspace/in/${SET}_test.parquet /workspace/in/${SET}_sub.csv "$OUT" > /workspace/logs/$JOB.log 2>&1
rc=$?
echo "{\"job\":\"$JOB\",\"set\":\"$SET\",\"topn\":$TOPN,\"ckpt\":\"$CKPT\",\"rc\":$rc,\"seconds\":$(( $(date +%s) - t0 ))}" > "$OUT/timing.json"
rm -rf "$OUT/work"
cat "$OUT/timing.json"; echo
grep "ice_rerank" /workspace/logs/$JOB.log | head -n 3
