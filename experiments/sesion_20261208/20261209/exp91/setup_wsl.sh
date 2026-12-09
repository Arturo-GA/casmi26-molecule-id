#!/bin/bash
# EXP91: ms-pred e2fc3a9 environment in WSL for the RTX 5070 Ti (Blackwell -> torch 2.7 + cu128).
set -uo pipefail
W=/root/exp91; M=$W/ms-pred; COMMIT=e2fc3a95022b585bc372f4e5b63ae3a2ca3b97c6
mkdir -p $W/logs
exec > >(tee -a $W/logs/setup.log) 2>&1
echo "setup start $(date -u +%FT%TZ)"
apt-get -qq update >/dev/null && apt-get -qq install -y git curl build-essential >/dev/null
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH=$HOME/.local/bin:$PATH
if [ ! -d $M/.git ]; then
  git init -q $M && git -C $M remote add origin https://github.com/coleygroup/ms-pred && \
  git -C $M fetch -q --depth 1 origin $COMMIT && git -C $M checkout -q FETCH_HEAD
fi
echo "ms-pred $(git -C $M rev-parse HEAD)"
sed -n '/dependencies/,/]/p' $M/pyproject.toml
cd $M
uv venv -q --python 3.11 .venv
PY=$M/.venv/bin/python
uv pip install -q --python $PY torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
uv pip install -q --python $PY torch-scatter torch-sparse -f https://data.pyg.org/whl/torch-2.7.0+cu128.html
uv pip install -q --python $PY torch-geometric "rdkit==2025.3.6" "pytorch-lightning>=2" pandas numpy scipy h5py pyarrow numba \
   tqdm pyyaml scikit-learn networkx matplotlib seaborn wandb einops "git+https://github.com/Thinklab-SJTU/pygmtools.git" linsatnet
uv pip install -q --python $PY --no-deps -e $M
$PY - <<'EOF'
import torch, torch_scatter, torch_sparse, rdkit, pytorch_lightning as pl
print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0), 'rdkit', rdkit.__version__, 'pl', pl.__version__)
x = torch.randn(1000, 64, device='cuda'); print('gpu ok', float((x @ x.T).sum()) != 0)
print('scatter', torch_scatter.scatter_add(torch.ones(4, device='cuda'), torch.tensor([0, 0, 1, 1], device='cuda')))
EOF
echo "setup end $(date -u +%FT%TZ)"
