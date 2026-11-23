#!/bin/bash
# ICE-FT evaluation jobs: score candidate lists with one or more intensity checkpoints (generator msg_all).
#   eval_sets.sh "CKPT1 CKPT2" "SET:TOPN SET:TOPN"
# A checkpoint name is a folder under ice_ckpt/ ; "untuned" and "own*" are created here from files in /workspace.
export R=/workspace/ice/ice_tree
CK=$R/sota/ice_ckpt
if [ ! -f $CK/untuned/best.ckpt ] && [ -f /workspace/untuned/inten.pt ]; then
  python - <<'EOF'
import os, pathlib
import torch
torch.serialization.add_safe_globals([pathlib.PosixPath])
a = torch.load('/workspace/ice/ice_tree/sota/ice_ckpt/tims_ft3/best.ckpt', map_location='cpu', weights_only=False)
b = torch.load('/workspace/untuned/inten.pt', map_location='cpu', weights_only=False)
assert set(a['state_dict']) == set(b['state_dict'])
a['state_dict'] = b['state_dict']
os.makedirs('/workspace/ice/ice_tree/sota/ice_ckpt/untuned', exist_ok=True)
torch.save(a, '/workspace/ice/ice_tree/sota/ice_ckpt/untuned/best.ckpt')
print('un-tuned checkpoint wrapped')
EOF
fi
for f in /workspace/own*.ckpt; do
  [ -f "$f" ] || continue
  n=$(basename "$f" .ckpt); mkdir -p $CK/$n; cp "$f" $CK/$n/best.ckpt
done
mkdir -p /workspace/out /workspace/logs
for C in $1; do
  for ST in $2; do
    S=${ST%%:*}; N=${ST##*:}; JOB=${S}_${C}
    [ -f /workspace/out/$JOB/timing.json ] && continue
    mkdir -p /workspace/out/$JOB
    t0=$(date +%s)
    cd /workspace
    CASMI_MAIN=$R/main ICE_TOPN=$N ICE_WEIGHTS="0.5" ICE_CKPT=$C python $R/kag/ice_rerank.py /workspace/in/${S}_test.parquet /workspace/in/${S}_sub.csv /workspace/out/$JOB > /workspace/logs/$JOB.log 2>&1
    echo "{\"job\":\"$JOB\",\"set\":\"$S\",\"topn\":$N,\"ckpt\":\"$C\",\"rc\":$?,\"seconds\":$(( $(date +%s) - t0 ))}" > /workspace/out/$JOB/timing.json
    rm -rf /workspace/out/$JOB/work
    cat /workspace/out/$JOB/timing.json; echo; grep "ICE predicted" /workspace/logs/$JOB.log
    tar -czf /workspace/eval_results.tgz -C /workspace --exclude=work out logs 2>/dev/null
  done
done
echo "EVAL_DONE $(date -u +%H:%M:%S)"
