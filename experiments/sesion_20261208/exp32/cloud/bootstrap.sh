#!/usr/bin/env bash
set -euo pipefail

export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq --no-install-recommends openssh-server
install -d -m 700 /root/.ssh
install -d /run/sshd /workspace/flare
printf '%s\n' "$FLARE_SSH_PUBKEY" > /root/.ssh/authorized_keys
chmod 600 /root/.ssh/authorized_keys
ssh-keygen -A
/usr/sbin/sshd -o PasswordAuthentication=no -o KbdInteractiveAuthentication=no -o PermitRootLogin=prohibit-password

export DGLBACKEND=pytorch OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
(
    python -m venv /opt/flare
    /opt/flare/bin/python -m pip install --no-cache-dir torch==2.0.1+cpu --index-url https://download.pytorch.org/whl/cpu
    /opt/flare/bin/python -m pip install --no-cache-dir 'numpy==1.26.4' 'dgl==1.1.3' 'dgllife==0.3.2' \
        'rdkit==2026.3.3' 'setuptools==69.5.1' 'packaging==25.0'
    /opt/flare/bin/python -c 'import dgl, dgllife, rdkit, torch; print(dgl.__version__, dgllife.__version__, rdkit.__version__, torch.__version__)'
    touch /workspace/flare/ready
) > /var/log/flare-python.log 2>&1 &
exec sleep infinity
