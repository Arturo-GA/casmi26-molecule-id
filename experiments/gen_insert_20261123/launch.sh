#!/bin/bash
# GEN-INSERT, this PC: wait for the pod's SSH, push the payload (no labels), arm the pod's own switch and start the chain.
#   bash experiments/gen_insert_20261123/launch.sh casmi-gins1 '2026-11-24 05:28:00' 3
cd "/c/Kaggle/CASMI 2026" || exit 1
export MSYS_NO_PATHCONV=1 MSYS2_ARG_CONV_EXCL="*"      # Git Bash must not rewrite the remote /workspace paths
NAME=${1:?pod name}
DEADLINE=${2:?deadline, UTC text}
K=${3:-3}
H=experiments/gen_insert_20261123
T=tools/runpod/transport.ps1
STAGE="$H/payload/_stage"
rm -rf "$STAGE" && mkdir -p "$STAGE"
cp $H/pod/frigid_gen2.py $H/pod/run_gen.sh $H/pod/status.sh $H/pod/start.sh "$STAGE/"
cp experiments/frigid_bench_20261123/pod/setup_frigid.sh experiments/frigid_bench_20261123/pod/fit_len.py experiments/frigid_bench_20261123/payload/len_train_smiles.txt "$STAGE/"
cp $H/payload/gen_in_R.parquet $H/payload/gen_in_R256.parquet $H/payload/gen_in_E.parquet tools/runpod/deadman.sh "$STAGE/"
tar -czf "$H/payload/gins_in.tgz" -C "$STAGE" .
ls -la "$H/payload/gins_in.tgz" | awk '{print "payload bytes", $5}'
ok=0
for i in $(seq 1 60); do
  if powershell -NoProfile -ExecutionPolicy Bypass -File "$T" run -Name "$NAME" -Remote "echo ssh-ok" 2>/dev/null | grep -q ssh-ok; then ok=1; break; fi
  sleep 10
done
[ $ok = 1 ] || { echo "SSH never came up"; exit 2; }
echo "ssh ready at $(date -u +%H:%M:%S)"
powershell -NoProfile -ExecutionPolicy Bypass -File "$T" run -Name "$NAME" -Remote "mkdir -p /workspace/gins_in /workspace/logs" || exit 3
powershell -NoProfile -ExecutionPolicy Bypass -File "$T" push -Name "$NAME" -Local "$H/payload/gins_in.tgz" -Remote /workspace/gins_in.tgz || exit 4
powershell -NoProfile -ExecutionPolicy Bypass -File "$T" run -Name "$NAME" -Remote "tar --no-same-owner -xzf /workspace/gins_in.tgz -C /workspace/gins_in && ls /workspace/gins_in | wc -l && bash /workspace/gins_in/start.sh '$DEADLINE' $K" || exit 5
echo "launched at $(date -u +%H:%M:%S)"
