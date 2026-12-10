#!/bin/bash
# EXP100 pod boot (runs after the self-delete timer is started). Logs only, no secrets, are served on port 8000.
mkdir -p /tmp/pub
cd /tmp/pub && (nohup python3 -m http.server 8000 --directory /tmp/pub >/dev/null 2>&1 &)
log(){ echo "$(date -u +%T) $*" >> /tmp/pub/boot.txt; }
log start; id >> /tmp/pub/boot.txt 2>&1; cat /etc/os-release | head -2 >> /tmp/pub/boot.txt
command -v sshd apt-get conda mamba >> /tmp/pub/boot.txt 2>&1
export DEBIAN_FRONTEND=noninteractive
timeout 600 apt-get update -qq > /tmp/pub/apt_update.txt 2>&1; log "update rc=$?"
timeout 600 apt-get install -y -qq --no-install-recommends openssh-server > /tmp/pub/apt_install.txt 2>&1; log "install rc=$?"
if [ ! -x /usr/sbin/sshd ]; then
  rm -f /etc/apt/sources.list.d/*; timeout 600 apt-get update -qq >> /tmp/pub/apt_update.txt 2>&1
  timeout 600 apt-get install -y -qq --no-install-recommends openssh-server >> /tmp/pub/apt_install.txt 2>&1; log "retry rc=$?"
fi
if [ ! -x /usr/sbin/sshd ] && command -v conda >/dev/null; then
  timeout 900 conda install -y -q -c conda-forge openssh > /tmp/pub/conda.txt 2>&1; log "conda rc=$?"
fi
SSHD=/usr/sbin/sshd; [ -x "$SSHD" ] || SSHD=$(command -v sshd)
mkdir -p /root/.ssh /run/sshd /var/run/sshd
echo "$PUBLIC_KEY" > /root/.ssh/authorized_keys; chmod 700 /root/.ssh; chmod 600 /root/.ssh/authorized_keys
ssh-keygen -A >> /tmp/pub/boot.txt 2>&1
"$SSHD" -E /tmp/pub/sshd.txt -o Port=22 -o ListenAddress=0.0.0.0 -o PubkeyAuthentication=yes -o AuthorizedKeysFile=/root/.ssh/authorized_keys -o PasswordAuthentication=no -o PermitRootLogin=prohibit-password; log "sshd=$SSHD rc=$?"
ss -ltnp >> /tmp/pub/boot.txt 2>&1 || netstat -ltnp >> /tmp/pub/boot.txt 2>&1
log done
sleep infinity
