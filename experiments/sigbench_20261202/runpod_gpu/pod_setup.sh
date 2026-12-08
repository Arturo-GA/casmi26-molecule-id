#!/bin/bash
# Pod environment for the isolayer GPU check (sigbench_20261202, Enmienda 21): Python 3.13 with the package versions
# of the 0.520 notebook's pinned Kaggle image (numpy 2.1.3, pandas 2.3.3, numba 0.61.2, lightgbm 4.6.0,
# rdkit 2026.3.3, pyarrow 23.0.1, torch 2.11.0+cu130). No Kaggle credential is ever present on the pod.
set -euo pipefail
exec > >(tee -a /root/gpucheck/setup.log) 2>&1
echo "setup start $(date -u +%FT%TZ)"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
echo "cpus $(nproc)"; free -g | head -2; df -h / | tail -1
TORCH_INDEX=${TORCH_INDEX:-https://download.pytorch.org/whl/cu130}
if ! command -v uv >/dev/null 2>&1; then
  python3 -m pip install -q --break-system-packages uv 2>/dev/null || python3 -m pip install -q uv
fi
export UV_PYTHON_INSTALL_DIR=/root/uvpy
uv python install 3.13
uv venv -q -p 3.13 /root/venv
uv pip install -q -p /root/venv/bin/python numpy==2.1.3 pandas==2.3.3 numba==0.61.2 lightgbm==4.6.0 \
    rdkit==2026.3.3 pyarrow==23.0.1
uv pip install -q -p /root/venv/bin/python torch==2.11.0 --index-url "$TORCH_INDEX"
/root/venv/bin/python - <<'EOF'
import sys, numpy, pandas, numba, lightgbm, rdkit, pyarrow, torch
print('python', sys.version.split()[0], 'numpy', numpy.__version__, 'pandas', pandas.__version__, 'numba', numba.__version__,
      'lightgbm', lightgbm.__version__, 'rdkit', rdkit.__version__, 'pyarrow', pyarrow.__version__, 'torch', torch.__version__)
print('cuda available', torch.cuda.is_available(), 'cuda build', torch.version.cuda,
      'device', torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
      'tf32 matmul', torch.backends.cuda.matmul.allow_tf32)
x = torch.randn(512, 512, device='cuda')
print('cuda matmul finite', bool(torch.isfinite(x @ x).all()))
EOF
echo "setup done $(date -u +%FT%TZ)"
