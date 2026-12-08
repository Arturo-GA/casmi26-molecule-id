#!/bin/bash
# C0 pod setup (PROTOCOL 10, downloads 2 and 3; addendum C). ms-pred (github.com/coleygroup/ms-pred, MIT) at commit
# e2fc3a9 and the Python packages of its own pyproject (uv sync --extra cu124, Python 3.11: torch 2.6.0+cu124,
# torch-scatter, torch-sparse, torch-geometric, rdkit 2025.03, pytorch-lightning, pygmtools from git, linsatnet), plus
# pyarrow and numba for our scripts and the runner. No credentials of any kind.
# Addendum C: data.dgl.ai (the only source of DGL wheels for torch 2.6) failed the TLS handshake from the pod and from
# the local machine on 7-dec-2026, so DGL is dropped from the pyproject before uv sync (the original is kept as
# pyproject.toml.orig, the diff goes to the log) and `import dgl` resolves to the pure-torch DGL stand-in of the public
# casmi26-glacier package (shim/dgl, verified by sha256 with the payload), the same stand-in the runner already used for
# scoring. GLACIER encodes the root with Graphormer (pure torch); its DGL calls are dgl.graph + ndata/edata/edges for
# ms-pred's own random_walk_pe and an isinstance check in the collate function, all covered by the stand-in. Only the
# dgl stand-in is put on the path: LinSATNet and torch_scatter stay the real packages for training.
set -uo pipefail
W=/workspace/c0
M=/workspace/ms-pred
COMMIT=e2fc3a95022b585bc372f4e5b63ae3a2ca3b97c6
mkdir -p $W/logs $W/markers $W/io
exec > >(tee -a $W/logs/setup.log) 2>&1
t0=$(date +%s)
fail() { echo "SETUP_FAILED: $*"; date -u +%FT%TZ > $W/markers/FAIL_SETUP; exit 1; }
echo "setup start $(date -u +%FT%TZ)"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
NP=$(nproc)
if [ -r /sys/fs/cgroup/cpu.max ]; then        # cgroup v2
  q=$(cut -d' ' -f1 /sys/fs/cgroup/cpu.max); p=$(cut -d' ' -f2 /sys/fs/cgroup/cpu.max)
  [ "$q" != max ] && NP=$(( q / p ))
elif [ -r /sys/fs/cgroup/cpu/cpu.cfs_quota_us ]; then   # cgroup v1
  q=$(cat /sys/fs/cgroup/cpu/cpu.cfs_quota_us); p=$(cat /sys/fs/cgroup/cpu/cpu.cfs_period_us)
  [ "$q" -gt 0 ] && NP=$(( q / p ))
fi
echo "nproc $(nproc) | cgroup cpus $NP | $(free -g | awk 'NR==2{print "memory GB", $2}') | disk $(df -h /workspace | tail -1 | awk '{print $4}') free"
command -v uv >/dev/null 2>&1 || python3 -m pip install -q --break-system-packages uv 2>/dev/null || python3 -m pip install -q uv
command -v uv >/dev/null 2>&1 || fail "no uv"
export UV_PYTHON_INSTALL_DIR=/workspace/uvpy UV_CACHE_DIR=/workspace/uvcache UV_LINK_MODE=copy
if [ ! -d $M/.git ]; then
  git init -q $M && git -C $M remote add origin https://github.com/coleygroup/ms-pred && \
  git -C $M fetch -q --depth 1 origin $COMMIT && git -C $M checkout -q FETCH_HEAD
fi
HEAD=$(git -C $M rev-parse HEAD 2>/dev/null)
echo "ms-pred commit $HEAD | checkout $(du -sh $M | cut -f1)"
[ "$HEAD" = "$COMMIT" ] || fail "wrong or missing ms-pred commit"
uv python install 3.11 || fail "python 3.11"
PYB=$(uv python find 3.11) || fail "python 3.11 not found"
# addendum C: the same pyproject without DGL (each removal must match exactly as many times as stated)
$PYB - <<'EOF' || fail "pyproject patch"
import difflib
from pathlib import Path
p, orig = Path('/workspace/ms-pred/pyproject.toml'), Path('/workspace/ms-pred/pyproject.toml.orig')
if not orig.exists():
    orig.write_text(p.read_text())
s0 = orig.read_text()
reps = [('"dgl", "torch-scatter"', '"torch-scatter"', 3),
        ('dgl = [\n    { index = "dgl-cpu", extra = "cpu" },\n    { index = "dgl-cu124", extra = "cu124" },\n'
         '    { index = "dgl-cu118", extra = "cu118" },\n]\n', '', 1)]
for v, u in (('cpu', 'torch-2.6/repo.html'), ('cu124', 'torch-2.6/cu124/repo.html'), ('cu118', 'torch-2.6/cu118/repo.html')):
    reps.append((f'[[tool.uv.index]]\nname = "dgl-{v}"\nurl = "https://data.dgl.ai/wheels/{u}"\nformat = "flat"\n'
                 'explicit = true\n\n', '', 1))
t = s0
for a, b, n in reps:
    assert t.count(a) == n, (a[:60], t.count(a), n)
    t = t.replace(a, b)
assert 'dgl' not in t.lower(), [ln for ln in t.splitlines() if 'dgl' in ln.lower()]
p.write_text(t)
d = ''.join(difflib.unified_diff(s0.splitlines(True), t.splitlines(True), 'pyproject.toml.orig', 'pyproject.toml'))
Path('/workspace/c0/io/pyproject_no_dgl.diff').write_text(d)
print('pyproject without dgl:', s0.lower().count('dgl'), '->', t.lower().count('dgl'), 'mentions;', len(d.splitlines()), 'diff lines')
EOF
cd $M
uv sync --extra cu124 --python 3.11 2>&1 | tail -n 5
PY=$M/.venv/bin/python
[ -x $PY ] || fail "no environment"
[ -f $M/uv.lock ] && cp $M/uv.lock $W/io/uv.lock
uv pip install -q -p $PY pyarrow numba 2>&1 | tail -n 3
$PY -c "import torch" 2>/dev/null || fail "uv sync did not install torch"
echo "packages installed in $(( $(date +%s) - t0 )) s; waiting for the verified payload (in/PAYLOAD_OK)"
for i in $(seq 1 720); do [ -f $W/in/PAYLOAD_OK ] && break; sleep 10; done
[ -f $W/in/PAYLOAD_OK ] || fail "no verified payload after 2 h"
SHIM=$W/in/casmi26-glacier/shim/dgl
[ -f $SHIM/__init__.py ] || fail "no dgl stand-in in the payload"
mkdir -p $W/dglshim && ln -sfn $SHIM $W/dglshim/dgl
SP=$($PY -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
echo $W/dglshim > $SP/c0_dgl_shim.pth
$PY - <<'EOF'
import importlib
import os
import sys
mods = ['numpy', 'torch', 'dgl', 'torch_scatter', 'pygmtools', 'LinSATNet', 'rdkit', 'pytorch_lightning', 'h5py',
        'pyarrow', 'pandas', 'numba', 'pathos']
v = {m: getattr(importlib.import_module(m), '__version__', '?') for m in mods}
import dgl
import LinSATNet
import torch_scatter
import torch
dgl_path = os.path.realpath(dgl.__file__)
assert v['dgl'] == '0.0-shim' and '/casmi26-glacier/shim/dgl/' in dgl_path, dgl_path
for m in (LinSATNet, torch_scatter):
    assert 'site-packages' in m.__file__ and 'shim' not in os.path.realpath(m.__file__), m.__file__
import ms_pred.common as common
from ms_pred.glacier.joint_model import JointModel
from ms_pred.glacier.dataset import IntenDataset, TreeProcessor
from ms_pred.magma import fragmentation
assert v['rdkit'].startswith('2025.03'), v['rdkit']
x = torch.randn(512, 512, device='cuda')
good = bool(torch.isfinite(x @ x).all())
print('env ok | python', sys.version.split()[0], '|', ' | '.join(f'{k} {val}' for k, val in v.items()),
      '| dgl from', dgl_path, '| cuda', torch.cuda.is_available(), torch.version.cuda, torch.cuda.get_device_name(0),
      '| matmul finite', good)
if good:
    open('/workspace/c0/markers/ENV_OK', 'w').write('ok\n')
EOF
du -sh $M/.venv /workspace/uvcache 2>/dev/null | awk '{print "size", $1, $2}'
echo "setup seconds $(( $(date +%s) - t0 ))"
[ -f $W/markers/ENV_OK ] || fail "environment check"
date -u +%FT%TZ > $W/markers/SETUP_DONE
echo SETUP_DONE
