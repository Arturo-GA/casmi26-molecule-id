#!/bin/bash
# End-to-end test of the FM-TAIL cell on the R10 real lists (fake Kaggle layout). Three variants are run from the
# same cell file by editing its two configuration lines; the resulting submission files are scored at home, where
# the labels are, and must reproduce the offline replay.
F=/workspace/fake2
rm -rf $F /workspace/out_cell; mkdir -p $F/input/enveda-casmi26-molecule-id-mass-spectra $F/working /workspace/out_cell
ln -s "$(readlink -f /workspace/ice)" $F/input/casmi26-timstof-iceberg
cp /workspace/in/A_test.parquet $F/input/enveda-casmi26-molecule-id-mass-spectra/test.parquet
run() {   # name, ckpt, topn, score_n, pipe
  cp /workspace/in/A_sub.csv $F/working/submission.csv
  cp /workspace/in/A_evidence.parquet $F/working/frozen_candidate_evidence.parquet
  sed -e "s/^ICE_MODE, ICE_W, ICE_TOPN, ICE_CKPT, ICE_TIMEOUT_S = .*/ICE_MODE, ICE_W, ICE_TOPN, ICE_CKPT, ICE_TIMEOUT_S = 'safe', 0.5, $3, '$2', 3600/" \
      -e "s/^ICE_SCORE_N, ICE_PIPE = .*/ICE_SCORE_N, ICE_PIPE = $4, $5/" /workspace/ice_cell.py > /workspace/cell_$1.py
  ICE_WORKING_DIR=$F/working ICE_INPUT_DIR=$F/input python /workspace/cell_$1.py 2>&1 | grep FM_TAIL
  cp $F/working/submission.csv /workspace/out_cell/$1.csv
}
run v1_n10 tims_ft3 10 10 False
run v2_n10 tims_ft3 10 25 True
run v2_n25 tims_ft3 25 25 True
run v0_n25 "" 25 25 True
tar -czf /workspace/out_cell.tgz -C /workspace out_cell
echo CELL_TEST_DONE
