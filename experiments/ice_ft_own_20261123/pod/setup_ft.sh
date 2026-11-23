#!/bin/bash
# ICE-FT pod setup: public ms-pred copy + checkpoints (anonymous, official kagglehub client), training dependencies,
# and the un-tuned ICEBERG of the public base as possible starting weights. No credentials involved.
mkdir -p /workspace/work /workspace/site /workspace/in /workspace/logs /workspace/untuned
PIP="pip install -q --root-user-action=ignore --break-system-packages"
t0=$(date +%s)
$PIP kagglehub 2>&1 | tail -n 1
SRC=$(python -c "import kagglehub; print(kagglehub.dataset_download('hjyact/casmi26-timstof-iceberg'))" 2>/workspace/logs/kagglehub.err | tail -n 1)
rm -rf /workspace/ice; ln -s "$SRC" /workspace/ice
cd /workspace/ice
$PIP $(ls *.whl | grep -v rdkit) 2>&1 | tail -n 2
$PIP rdkit==2026.3.3 pyarrow pandas matplotlib seaborn h5py multiprocess pathos scipy tensorboard pyyaml pygmtools 2>&1 | tail -n 2
python - <<'EOF'
import os, shutil
import kagglehub
for f in ('casmi26-iceberg/ckpt/inten.pt', 'casmi26-iceberg/ckpt/gen.pt', 'casmi26-iceberg/ice_runner.py'):
    try:
        p = kagglehub.dataset_download('dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets', path=f)
        shutil.copy(p, '/workspace/untuned/' + os.path.basename(f))
        print('got', f, os.path.getsize(p))
    except Exception as e:
        print('could not get', f, repr(e)[:200])
EOF
cp /workspace/sitecustomize.py /workspace/site/
python -c "import torch, h5py, pathos, pytorch_lightning, pygmtools; print('env ok: torch', torch.__version__, 'cuda', torch.cuda.is_available(), '| cpus', __import__('os').cpu_count())"
echo "setup seconds $(( $(date +%s) - t0 ))"
echo SETUP_DONE
