#!/bin/bash
# FRIGID-BENCH / MIST: public MIST checkpoints and reference data (Zenodo 23303289, MIT licence). No credentials.
mkdir -p /workspace/mist/ckpt /workspace/mist/ref /workspace/mist/io /workspace/logs
cd /workspace/mist
Z=https://zenodo.org/api/records/23303289/files
get() { [ -s "$2" ] || curl -sL --retry 3 -o "$2" "$Z/$1/content"; ls -la "$2" | awk '{print $5, $9}'; }
get mist_msg_aug.ckpt ckpt/mist_msg_aug.ckpt
get mist_canopus_aug.ckpt ckpt/mist_canopus_aug.ckpt
get msg_compact.tar.gz ref/msg_compact.tar.gz
get canopus_compact.tar.gz ref/canopus_compact.tar.gz
get canopus_all.tar.gz ref/canopus_all.tar.gz
get msg_all.tar.gz ref/msg_all.tar.gz
cd ref
for f in msg_compact canopus_compact canopus_all msg_all; do
  mkdir -p x_$f
  [ -f x_$f/.done ] || { tar -xzf $f.tar.gz -C x_$f --no-same-owner && touch x_$f/.done; }
  echo "== $f"; find x_$f -maxdepth 4 | head -n 40; du -sh x_$f | cut -f1
done
echo MIST_SETUP_DONE
