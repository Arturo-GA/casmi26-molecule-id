#!/bin/bash
# GEN-INSERT pod helper: two downloads of the same public checkpoint archive are running (the setup script's single
# connection and a multi-connection one). Use whichever finishes first and stop the other.
#   setsid nohup bash /workspace/gins_in/swap_ckpt.sh > /workspace/logs/swap_ckpt.log 2>&1 < /dev/null &
cd /workspace/frigid || exit 1
WANT=2614091122
while true; do
  if ! pgrep -x curl > /dev/null; then
    pkill -x aria2c
    rm -f ckpt2.tar.gz ckpt2.tar.gz.aria2
    echo "single connection finished first $(date -u +%H:%M:%S)"
    break
  fi
  if [ -f ckpt2.tar.gz ] && [ ! -f ckpt2.tar.gz.aria2 ] && ! pgrep -x aria2c > /dev/null; then
    if [ "$(stat -c %s ckpt2.tar.gz)" = "$WANT" ]; then
      mv -f ckpt2.tar.gz ckpt.tar.gz
      pkill -x curl
      echo "multi-connection finished first $(date -u +%H:%M:%S)"
    else
      echo "multi-connection ended with the wrong size: left to the single connection $(date -u +%H:%M:%S)"
      rm -f ckpt2.tar.gz
    fi
    break
  fi
  sleep 5
done
