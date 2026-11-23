#!/bin/bash
# MIST-FT pod setup: public FRIGID repository (it vendors the MIST model code), the public MIST checkpoint and the
# public MassSpecGym compact cache (Zenodo 23303289, MIT). No credentials involved.
set -u
mkdir -p /workspace/mist/ckpt /workspace/mist/ref /workspace/mist/io /workspace/mist/in /workspace/mist/runs /workspace/logs /workspace/frigid
t0=$(date +%s)
pip install -q --root-user-action=ignore --break-system-packages rdkit pandas pyarrow tqdm h5py 2>&1 | tail -n 1
if [ ! -d /workspace/frigid/FRIGID ]; then
  git clone -q https://github.com/coleygroup/FRIGID /workspace/frigid/FRIGID
  (cd /workspace/frigid/FRIGID && git checkout -q 5adba44b643e444b5b28e54645ce8dde11df2437)
fi
(cd /workspace/frigid/FRIGID && git log -1 --format='FRIGID commit %H')
cd /workspace/mist
Z=https://zenodo.org/api/records/23303289/files
get() { [ -s "$2" ] || curl -sL --retry 3 -o "$2" "$Z/$1/content"; ls -la "$2" | awk '{print $5, $9}'; }
get mist_msg_aug.ckpt ckpt/mist_msg_aug.ckpt &
get msg_compact.tar.gz ref/msg_compact.tar.gz
wait
sha256sum ckpt/mist_msg_aug.ckpt | cut -c1-64
mkdir -p ref/x_msg_compact
[ -f ref/x_msg_compact/.done ] || { tar -xzf ref/msg_compact.tar.gz -C ref/x_msg_compact --no-same-owner && touch ref/x_msg_compact/.done; }
python - <<'EOF'
import sys
import numpy, rdkit, torch
sys.path.insert(0, '/workspace/frigid/FRIGID/src')
from mist.models.checkpoint import load_mist_checkpoint
m = load_mist_checkpoint('/workspace/mist/ckpt/mist_msg_aug.ckpt')
print('env ok | torch', torch.__version__, 'cuda', torch.cuda.is_available(), '| numpy', numpy.__version__, '| rdkit', rdkit.__version__,
      '| parameters', sum(p.numel() for p in m.parameters()))
EOF
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "cores $(nproc) | $(free -g | sed -n 2p | awk '{print "memory GB", $2}') | disk $(df -h /workspace | tail -1 | awk '{print $4}') free"
echo "setup seconds $(( $(date +%s) - t0 ))"
echo MISTFT_SETUP_DONE
