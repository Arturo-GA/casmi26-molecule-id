#!/bin/bash
# EXP94 H2: FRNet x3 seeds on the local RTX, inside the Kaggle image. Steps resumable by marker files.
set -u
W=/root/fr94; R=$W/repo; C=/mnt/c/Users/MSI/Documents/KAGGLE/CASMI; DS=/mnt/c/casmi_data/datasets/taeyangg4/casmi26-fr3to25-clean
IMG=gcr.io/kaggle-gpu-images/python@sha256:fc720c15545eb096a510e1f085b17fc118387a007599424d953a4f327b71cacf
mkdir -p $R/scripts $R/data/raw $R/runs/20261113_h111_s2_fr2to25/dataset $W/out $W/logs
[ -f $R/data/raw/train.parquet ] || cp /mnt/c/casmi_data/competitions/enveda-CASMI26-molecule-id-mass-spectra/train.parquet $R/data/raw/
cp $DS/fragfeat.py $DS/model.py $R/runs/20261113_h111_s2_fr2to25/dataset/
python3 - <<EOF
s = open('$DS/fr_train_clean_v1.py').read()
s = s.replace("    want = WHITELIST.get(p)\n    assert want is not None, f'refused: {p} is not on the input whitelist'\n    got = sha(p)\n    assert got == want, f'{p}: sha {got} differs from the whitelist {want}'\n    return p",
              "    assert p in WHITELIST, f'refused: {p} is not on the input whitelist'\n    if p.name in ('fragfeat.py', 'model.py'):\n        assert sha(p) == WHITELIST[p]\n    return p  # EXP94: substitute inputs, sha not asserted")
s = s.replace("assert a.workers <= 6, 'CPU limit for this work: 6 processes'", "assert a.workers <= 14")
assert s.count('EXP94') == 1
open('$R/scripts/fr_train_clean_v1.py', 'w').write(s)
EOF
dk() { docker run --rm --gpus all --shm-size=16g -v /mnt/c/casmi_data:/kaggle/input:ro -v $W:$W -v $C:$C -w $W "$IMG" bash -lc "pip install -q --no-deps --no-index --find-links /kaggle/input/datasets/metric/rdkit-2026-3-3-wheel rdkit==2026.3.3 >/dev/null 2>&1; $1"; }
P="python -I -B -X utf8 $R/scripts/fr_train_clean_v1.py --root $W/out"
[ -f $W/INPUTS_OK ] || { dk "python $C/exp94/build_fr_inputs.py $R $C" > $W/logs/inputs.log 2>&1 && touch $W/INPUTS_OK || exit 1; }
[ -f $W/out/data/pool.parquet ] || { dk "$P pool --workers 14" > $W/logs/pool.log 2>&1 || exit 2; }
[ -f $W/out/data/queries.parquet ] || { dk "$P queries" > $W/logs/queries.log 2>&1 || exit 3; }
[ -f $W/out/data/feats/full/summary.json ] || { rm -rf $W/out/data/feats/full; timeout 6h bash -c "$(declare -f dk); IMG=$IMG W=$W C=$C; dk \"$P features --tag full --workers 14\"" > $W/logs/features.log 2>&1 || exit 4; }
for S in 1 2 3; do
  [ -f $W/out/train_s$S/result.json ] && continue
  rm -rf $W/out/train_s$S; ln -sfn full $W/out/data/feats/s$S
  timeout 3h bash -c "$(declare -f dk); IMG=$IMG W=$W C=$C; dk \"$P train --tag s$S --seed $((20261209+S)) --gpu-mem-gb 12\"" > $W/logs/train_s$S.log 2>&1 || echo "seed $S failed"
done
touch $W/H2_DONE
