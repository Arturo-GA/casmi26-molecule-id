#!/bin/bash
# MIST-VOTE: run the notebook cell end to end on a Kaggle-like folder layout (inputs: a test.parquet and a
# submission.csv of one of the benches).   bash cell_test.sh CKPT_FILE MODE MARGIN [SET]
# Writes /workspace/kag/working_<tag>/submission.csv and the cell report.
CK=$1; MODE=$2; MARGIN=$3; S=${4:-C}
K=/workspace/kag
TAG=$(basename $CK .pt)_${MODE}_${MARGIN}_${S}_${PROTECT:-Q2}
mkdir -p $K/input/enveda-casmi26-molecule-id-mass-spectra $K/input/casmi26-mist-ft $K/working_$TAG
cp /workspace/mist/in/${S}_test.parquet $K/input/enveda-casmi26-molecule-id-mass-spectra/test.parquet
rm -rf $K/input/casmi26-mist-ft/mist_scaled $K/input/casmi26-mist-ft/mist_scaled__*.py
if [ "${FLAT:-0}" = 1 ]; then        # the layout the Kaggle CLI uploads: no folders, the model files next to mist_lite.py
  for f in chemistry form_embedders transformer_layer modules scaled_mist; do cp /workspace/mist/lite/mist_scaled/$f.py $K/input/casmi26-mist-ft/mist_scaled__$f.py; done
  TAG=${TAG}_flat; mkdir -p $K/working_$TAG
else
  cp -r /workspace/mist/lite/mist_scaled $K/input/casmi26-mist-ft/mist_scaled
  rm -rf $K/input/casmi26-mist-ft/mist_scaled/__pycache__
fi
cp /workspace/mist/lite/mist_lite.py $K/input/casmi26-mist-ft/mist_lite.py
cp /workspace/mist/out/$(basename $CK) $K/input/casmi26-mist-ft/mist_ft.pt
cp /workspace/mist/in/${S}_sub.csv $K/working_$TAG/submission.csv
# the list before the spectral-library layer, when the bench has it (the protection rules read it)
[ -f /workspace/mist/in/${S}_pre_apex.csv ] && cp /workspace/mist/in/${S}_pre_apex.csv $K/working_$TAG/submission_pre_apex_extlib.csv
sed -e "s/^MIST_MODE, MIST_W, MIST_TOPN, MIST_MARGIN, MIST_TAU = .*/MIST_MODE, MIST_W, MIST_TOPN, MIST_MARGIN, MIST_TAU = '$MODE', 0.5, 10, $MARGIN, 0.0/" /workspace/mist/mist_cell.py > $K/cell_$TAG.py
sed -i -e "s/^MIST_PROTECT = .*/MIST_PROTECT = '${PROTECT:-Q2}'/" $K/cell_$TAG.py
grep -n "^MIST_MODE\|^MIST_PROTECT" $K/cell_$TAG.py
cd $K && MIST_WORKING_DIR=$K/working_$TAG MIST_INPUT_DIR=$K/input python cell_$TAG.py 2>&1 | grep -v Warning | tail -n 3 | cut -c1-600
ls -la $K/working_$TAG | awk '{print $5, $9}'
