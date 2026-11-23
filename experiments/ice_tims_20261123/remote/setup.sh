#!/bin/bash
# ICE-TIMS pod setup: public dataset through the official kagglehub client (anonymous: public datasets need no
# credentials), wheels, environment report. No credentials involved. The image manages Python system-wide (PEP 668),
# so pip needs --break-system-packages inside this throwaway container.
mkdir -p /workspace/in /workspace/out /workspace/logs
cd /workspace
PIP="pip install -q --root-user-action=ignore --break-system-packages"
echo "gpu: $(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader)"
echo "python: $(python --version 2>&1) | cpus: $(nproc) | ram_gb: $(free -g | awk '/Mem:/{print $2}') | disk: $(df -h /workspace | tail -1 | awk '{print $4}') free"
t0=$(date +%s)
$PIP kagglehub 2>&1 | tail -n 2
SRC=$(python -c "import kagglehub; print(kagglehub.dataset_download('hjyact/casmi26-timstof-iceberg'))" 2>/workspace/logs/kagglehub.err | tail -n 1)
echo "dataset at: $SRC | $(du -sm "$SRC" | cut -f1) MB in $(( $(date +%s) - t0 )) s"
rm -rf /workspace/ice; ln -s "$SRC" /workspace/ice
ls /workspace/ice | tr '\n' ' '; echo
cd /workspace/ice
$PIP $(ls *.whl | grep -v rdkit) 2>&1 | tail -n 3
$PIP rdkit==2026.3.3 pyarrow pandas 2>&1 | tail -n 3
python -c "import torch, polars, rdkit, torch_geometric, pytorch_lightning, pyarrow, pandas; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), '| polars', polars.__version__, '| rdkit', rdkit.__version__, '| pyg', torch_geometric.__version__, '| pl', pytorch_lightning.__version__)"
echo "setup seconds: $(( $(date +%s) - t0 ))"
echo SETUP_DONE
