#!/bin/bash
# GEN-INSERT pod: a Kaggle-like environment to rehearse the notebook cell before anything goes to Kaggle.
#  - Python 3.13 with the session packages Kaggle's image provides (torch 2.10 cu128, numpy, pandas, pyarrow, rdkit);
#  - the public generator dataset's layout rebuilt from public sources: the same 95 wheel versions downloaded from
#    PyPI into wheels313/, the repository's src as frigid_src/, the tokenizer cache with its snapshot files EMPTY (the
#    way dataset storage keeps symlinks, so the cell's repair is exercised), and the original checkpoint.
# Prints one screen and ends with KG_ENV_DONE or KG_ENV_FAILED.
set -u
KG=/workspace/kg
mkdir -p $KG/input/casmi26-frigid-e1/wheels313 $KG/input/frigidckpts-casmi26 $KG/working /workspace/logs
cd $KG
[ -d $KG/env ] || uv venv --python 3.13 $KG/env 2>&1 | tail -n 1
PY=$KG/env/bin/python
uv pip install -q --python $PY torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128 2>&1 | tail -n 2
uv pip install -q --python $PY numpy pandas pyarrow rdkit==2025.3.6 pip 2>&1 | tail -n 2
ok=0; bad=""
while read -r req; do
  [ -z "$req" ] && continue
  if $PY -m pip download -q --no-deps --only-binary=:all: -d $KG/input/casmi26-frigid-e1/wheels313 "$req" > /dev/null 2>&1; then ok=$((ok + 1)); else bad="$bad $req"; fi
done < /workspace/gins_in/wheels313.txt
echo "wheels downloaded: $ok | not found:$bad"
rm -rf $KG/input/casmi26-frigid-e1/frigid_src && cp -r /workspace/frigid/FRIGID/src $KG/input/casmi26-frigid-e1/frigid_src
HUB=$(ls -d ~/.cache/huggingface/hub/models--datamol-io--safe-gpt 2>/dev/null | head -n 1)
if [ -n "$HUB" ]; then
  D=$KG/input/casmi26-frigid-e1/safes/models--datamol-io--safe-gpt
  rm -rf $D && mkdir -p $D
  cp -rL $HUB/blobs $D/blobs
  mkdir -p $D/refs && cp $HUB/refs/main $D/refs/main 2>/dev/null
  for f in $HUB/snapshots/*/*; do
    s=$(basename $(dirname $f)); mkdir -p $D/snapshots/$s; : > $D/snapshots/$s/$(basename $f)      # empty placeholders
  done
  echo "tokenizer cache: blobs $(ls $D/blobs | wc -l) | snapshot files (empty) $(ls $D/snapshots/*/ | wc -l)"
else
  echo "tokenizer cache not found"
fi
ln -sf /workspace/frigid/frigid_pretrained_checkpoints/DLM.ckpt $KG/input/frigidckpts-casmi26/DLM.ckpt
$PY - <<'EOF'
import torch, numpy, pandas, rdkit
print('kg env: python 3.13 | torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'gpus', torch.cuda.device_count(), '| numpy', numpy.__version__, '| pandas', pandas.__version__, '| rdkit', rdkit.__version__)
EOF
if [ "$ok" -ge 80 ] && [ -n "$HUB" ]; then echo KG_ENV_DONE; else echo KG_ENV_FAILED; fi
