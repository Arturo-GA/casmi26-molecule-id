#!/bin/bash
# Restart the generator stage with 4 parts at a time (6 exhausted the 24 GB of the GPU; the GPU is the bottleneck anyway).
pkill -f "bash /workspace/full.sh" 2>/dev/null
pkill -f "ms_pred.iceberg.predict_gen" 2>/dev/null
sleep 5
cd /workspace/work
for d in results/tims_e180/preds_p*; do [ -f "$d/DONE" ] || rm -rf "$d"; done
sed -e 's/^CONC=6/CONC=4/' /workspace/full.sh > /workspace/full2.sh
mv /workspace/logs/full.log /workspace/logs/full_attempt1.log 2>/dev/null
mkdir -p /workspace/logs/gen_attempt1; mv /workspace/logs/gen_p*.log /workspace/logs/gen_attempt1/ 2>/dev/null
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
nohup bash /workspace/full2.sh > /workspace/logs/full.log 2>&1 < /dev/null &
sleep 2
echo "restarted with $(grep -c '' /workspace/full2.sh) lines, CONC=$(grep '^CONC=' /workspace/full2.sh)"
