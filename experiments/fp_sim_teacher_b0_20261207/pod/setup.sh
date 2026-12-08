#!/bin/bash
# B0 pod setup. One Python 3.10 environment with the versions FRIGID pins (torch 2.6.0+cu124), used both for the MIST
# fine-tuning and for the FRIGID generation (frigid_bench ran MIST in this same environment). FRIGID repository at the
# commit mist_ft used; public MIST checkpoint and MassSpecGym compact cache (Zenodo 23303289, MIT); FRIGID pretrained
# checkpoints (Zenodo 23543494, Apache-2.0); public SAFE tokenizer (json/txt only). No credentials of any kind.
set -uo pipefail
W=/workspace/b0
F=/workspace/frigid
mkdir -p $W/ckpt $W/ref $W/logs $W/markers $F
exec > >(tee -a $W/logs/setup.log) 2>&1
t0=$(date +%s)
echo "setup start $(date -u +%FT%TZ)"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
echo "cpus $(nproc) | $(free -g | awk 'NR==2{print "memory GB", $2}') | disk $(df -h /workspace | tail -1 | awk '{print $4}') free"
command -v uv >/dev/null 2>&1 || python3 -m pip install -q --break-system-packages uv 2>/dev/null || python3 -m pip install -q uv
export UV_PYTHON_INSTALL_DIR=/workspace/uvpy
# downloads in the background while the environment installs
cd $W
Z=https://zenodo.org/api/records/23303289/files
get() { [ -s "$2" ] || curl -sL --fail --retry 3 -o "$2" "$Z/$1/content"; ls -la "$2" | awk '{print "downloaded", $5, $9}'; }
( get mist_msg_aug.ckpt ckpt/mist_msg_aug.ckpt ) &
D1=$!
( get msg_compact.tar.gz ref/msg_compact.tar.gz ) &
D2=$!
( if [ ! -f $F/frigid_pretrained_checkpoints/DLM.ckpt ]; then
    curl -sL --fail --retry 3 -o $F/ckpt.tar.gz https://zenodo.org/records/23543494/files/frigid_pretrained_checkpoints.tar.gz
    ls -la $F/ckpt.tar.gz | awk '{print "frigid archive bytes", $5}'
    sha256sum $F/ckpt.tar.gz | cut -c1-64 | awk '{print "frigid archive sha256", $1}'
    tar -xzf $F/ckpt.tar.gz -C $F && rm -f $F/ckpt.tar.gz
  fi ) &
D3=$!
uv python install 3.10
[ -x $W/env/bin/python ] || uv venv -q --seed -p 3.10 $W/env
PY=$W/env/bin/python
uv pip install -q -p $PY torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124 2>&1 | tail -n 2
uv pip install -q -p $PY numpy==1.26.4 lightning==2.5.1 transformers==4.52.4 safe-mol==0.1.13 datamol rdkit bionemo-moco==0.0.2.1 \
  pandas pyarrow joblib ngboost hydra-core==1.3.2 omegaconf==2.3.0 datasets==2.18.0 einops==0.7.0 "jaxtyping>=0.2.34" "pot>=0.9.5" \
  scikit-learn tqdm pyyaml huggingface_hub h5py 2>&1 | tail -n 3
if [ ! -d $F/FRIGID/.git ]; then
  git init -q $F/FRIGID && git -C $F/FRIGID remote add origin https://github.com/coleygroup/FRIGID && \
  git -C $F/FRIGID fetch -q --depth 1 origin 5adba44b643e444b5b28e54645ce8dde11df2437 && git -C $F/FRIGID checkout -q FETCH_HEAD
fi
git -C $F/FRIGID log -1 --format='FRIGID commit %H %cd'
(cd $F/FRIGID && uv pip install -q -p $PY -e . --no-deps 2>&1 | tail -n 1)
# upstream workaround (env/fix_safe_imports.sh): safe-mol 0.1.13 imports symbols removed from recent transformers;
# only the converter is needed on the generation path
SP=$($PY -c "import sysconfig; print(sysconfig.get_paths()['purelib'])")
if [ -f "$SP/safe/__init__.py" ] && ! grep -q "FRIGID-trim" "$SP/safe/__init__.py"; then
  cp "$SP/safe/__init__.py" "$SP/safe/__init__.py.orig"
  printf '# FRIGID-trim: converter only\nfrom .converter import SAFEConverter, decode, encode\n' > "$SP/safe/__init__.py"
fi
wait $D1 $D2 $D3   # only the downloads: a bare wait in bash >= 5.1 also waits for the tee of the log, which never ends
mkdir -p ref/x_msg_compact
[ -f ref/x_msg_compact/.done ] || { tar -xzf ref/msg_compact.tar.gz -C ref/x_msg_compact --no-same-owner && touch ref/x_msg_compact/.done; }
sha256sum ckpt/mist_msg_aug.ckpt ref/msg_compact.tar.gz | awk '{print "sha256", $1, $2}'
ls -la $F/frigid_pretrained_checkpoints/ | tail -n 5
$PY - <<'EOF'
import sys
sys.path.insert(0, '/workspace/frigid/FRIGID/src')
import numpy, rdkit, torch, transformers, lightning
from huggingface_hub import snapshot_download
p = snapshot_download('datamol-io/safe-gpt', allow_patterns=['*.json', '*.txt'])
print('tokenizer cached at', p)
from mist.models.checkpoint import load_mist_checkpoint
m = load_mist_checkpoint('/workspace/b0/ckpt/mist_msg_aug.ckpt')
print('env ok | python', sys.version.split()[0], '| torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.version.cuda,
      '| numpy', numpy.__version__, '| rdkit', rdkit.__version__, '| transformers', transformers.__version__, '| MIST parameters', sum(p.numel() for p in m.parameters()))
x = torch.randn(512, 512, device='cuda')
good = bool(torch.isfinite(x @ x).all()) and bool(torch.isfinite((x.bfloat16() @ x.bfloat16()).float()).all())
print('cuda matmul finite (fp32 and bf16)', good)
if good:
    open('/workspace/b0/markers/ENV_OK', 'w').write('ok\n')
EOF
ok=1
[ -f $W/markers/ENV_OK ] || ok=0
[ -s $W/ckpt/mist_msg_aug.ckpt ] || ok=0
[ -f $W/ref/x_msg_compact/.done ] || ok=0
[ -f $F/frigid_pretrained_checkpoints/DLM.ckpt ] || ok=0
echo "setup seconds $(( $(date +%s) - t0 ))"
if [ $ok = 1 ]; then date -u +%FT%TZ > $W/markers/SETUP_DONE; echo SETUP_DONE; else echo SETUP_FAILED; fi
