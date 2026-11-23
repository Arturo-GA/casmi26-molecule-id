#!/bin/bash
# FRIGID-BENCH pod setup: upstream FRIGID (github.com/coleygroup/FRIGID) in its own Python 3.10 environment with the
# versions the repository pins, the public Zenodo checkpoint and the public SAFE tokenizer. No credentials involved.
set -u
mkdir -p /workspace/frigid /workspace/logs
cd /workspace/frigid
t0=$(date +%s)
pip install -q --root-user-action=ignore --break-system-packages uv 2>&1 | tail -n 1
[ -d /workspace/frigid/env ] || uv venv --python 3.10 /workspace/frigid/env 2>&1 | tail -n 1
PY=/workspace/frigid/env/bin/python
uv pip install -q --python $PY torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124 2>&1 | tail -n 2
uv pip install -q --python $PY numpy==1.26.4 lightning==2.5.1 transformers==4.52.4 safe-mol==0.1.13 datamol rdkit bionemo-moco==0.0.2.1 \
  pandas pyarrow joblib ngboost hydra-core==1.3.2 omegaconf==2.3.0 datasets==2.18.0 einops==0.7.0 "jaxtyping>=0.2.34" "pot>=0.9.5" scikit-learn tqdm pyyaml huggingface_hub 2>&1 | tail -n 3
[ -d /workspace/frigid/FRIGID ] || git clone -q --depth 1 https://github.com/coleygroup/FRIGID /workspace/frigid/FRIGID
cd /workspace/frigid/FRIGID && git log -1 --format='FRIGID commit %H %cd' && uv pip install -q --python $PY -e . --no-deps 2>&1 | tail -n 1
# upstream workaround (env/fix_safe_imports.sh): safe-mol 0.1.13 imports symbols removed from recent transformers;
# only the converter is needed on the generation path
SP=$($PY -c "import sysconfig; print(sysconfig.get_paths()['purelib'])")
if [ -f "$SP/safe/__init__.py" ] && ! grep -q "FRIGID-trim" "$SP/safe/__init__.py"; then
  cp "$SP/safe/__init__.py" "$SP/safe/__init__.py.orig"
  printf '# FRIGID-trim: converter only\nfrom .converter import SAFEConverter, decode, encode\n' > "$SP/safe/__init__.py"
fi
cd /workspace/frigid
if [ ! -f frigid_pretrained_checkpoints/DLM.ckpt ]; then
  curl -sL -o ckpt.tar.gz https://zenodo.org/records/23543494/files/frigid_pretrained_checkpoints.tar.gz
  ls -la ckpt.tar.gz | awk '{print "archive bytes", $5}'
  tar -xzf ckpt.tar.gz && rm -f ckpt.tar.gz
fi
ls -la frigid_pretrained_checkpoints/ | tail -n 4
$PY - <<'EOF'
from huggingface_hub import snapshot_download
p = snapshot_download('datamol-io/safe-gpt', allow_patterns=['*.json', '*.txt'])
print('tokenizer cached at', p)
import torch, numpy, transformers, lightning, safe
print('env ok: python 3.10 | torch', torch.__version__, 'cuda', torch.cuda.is_available(), '| numpy', numpy.__version__, '| transformers', transformers.__version__, '| lightning', lightning.__version__)
EOF
echo "setup seconds $(( $(date +%s) - t0 ))"
echo FRIGID_SETUP_DONE
