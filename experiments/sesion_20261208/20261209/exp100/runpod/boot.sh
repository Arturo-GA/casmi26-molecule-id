#!/bin/bash
# EXP100 pod boot (runs after the stop timer is started). Logs only, no secrets, are served on port 8000.
# The Kaggle image ships an sshd_config with ListenAddress 127.0.0.1 / Port 2222: run sshd with our own config file.
mkdir -p /tmp/pub
cd /tmp/pub && (nohup python3 -m http.server 8000 --directory /tmp/pub >/dev/null 2>&1 &)
log(){ echo "$(date -u +%T) $*" >> /tmp/pub/boot.txt; }
log start
[ -x /usr/sbin/sshd ] || { apt-get update -qq; DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends openssh-server; } > /tmp/pub/apt.txt 2>&1
mkdir -p /root/.ssh /run/sshd /var/run/sshd
echo "$PUBLIC_KEY" > /root/.ssh/authorized_keys; chmod 700 /root/.ssh; chmod 600 /root/.ssh/authorized_keys
ssh-keygen -A >> /tmp/pub/boot.txt 2>&1
cat > /etc/ssh/sshd_exp100 <<'EOF'
Port 22
ListenAddress 0.0.0.0
PermitRootLogin prohibit-password
PasswordAuthentication no
KbdInteractiveAuthentication no
PubkeyAuthentication yes
AuthorizedKeysFile /root/.ssh/authorized_keys
HostKey /etc/ssh/ssh_host_ed25519_key
HostKey /etc/ssh/ssh_host_rsa_key
UsePAM no
StrictModes no
ClientAliveInterval 30
Subsystem sftp internal-sftp
EOF
/usr/sbin/sshd -t -f /etc/ssh/sshd_exp100 >> /tmp/pub/boot.txt 2>&1; log "sshd -t rc=$?"
/usr/sbin/sshd -f /etc/ssh/sshd_exp100 -E /tmp/pub/sshd.txt; log "sshd rc=$?"
ss -ltnp >> /tmp/pub/boot.txt 2>&1
[ -n "$RUNPOD_API_KEY" ] && log "pod key present" || log "pod key MISSING"
log done
sleep infinity
