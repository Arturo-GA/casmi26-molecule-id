#!/bin/bash
# End-to-end test of the notebook cell on Linux with a fake Kaggle layout (24 molecules of the visible test).
# 1) normal run: the file must change and equal the direct run of the author's script;
# 2) dataset missing: the file must stay byte-identical and the report must carry the error.
rm -rf /workspace/fake /tmp/ice_lib /tmp/ice_fb /tmp/ice_out
mkdir -p /workspace/fake/input/enveda-casmi26-molecule-id-mass-spectra /workspace/fake/working /workspace/fake/empty
ln -s "$(readlink -f /workspace/ice)" /workspace/fake/input/casmi26-timstof-iceberg
cp /workspace/in/C24_test.parquet /workspace/fake/input/enveda-casmi26-molecule-id-mass-spectra/test.parquet
cp /workspace/in/C24_sub.csv /workspace/fake/working/submission.csv
cd /workspace
ICE_WORKING_DIR=/workspace/fake/working ICE_INPUT_DIR=/workspace/fake/input python /workspace/ice_cell.py 2>&1 | tail -n 6
python - <<'EOF'
import pandas as pd
a = pd.read_csv('/workspace/fake/working/submission_pre_ice.csv', dtype=str, keep_default_na=False)
b = pd.read_csv('/workspace/fake/working/submission.csv', dtype=str, keep_default_na=False)
c = pd.read_csv('/workspace/out/c24_n10_ft3/sub_safe_w0.5.csv', dtype=str, keep_default_na=False)
print('TEST1 rows', len(a), '| changed', int((a.smiles != b.smiles).sum()), '| leaders kept', bool((a.smiles.str.split(';').str[0] == b.smiles.str.split(';').str[0]).all()),
      '| equal to the direct run of the author script:', bool((b.smiles.values == c.smiles.values).all()))
EOF
cp /workspace/in/C24_sub.csv /workspace/fake/working/submission.csv
before=$(sha256sum /workspace/fake/working/submission.csv | cut -c1-16)
ICE_WORKING_DIR=/workspace/fake/working ICE_INPUT_DIR=/workspace/fake/empty python /workspace/ice_cell.py 2>&1 | tail -n 2
after=$(sha256sum /workspace/fake/working/submission.csv | cut -c1-16)
echo "TEST2 untouched on failure: $([ "$before" = "$after" ] && echo yes || echo NO)"
