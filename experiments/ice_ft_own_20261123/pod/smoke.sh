#!/bin/bash
# ICE-FT smoke: the whole chain on ~900 molecules. Each stage reports its seconds; the script stops at the first failure.
export ICE=/workspace/ice/ice_tree/sota
export PYTHONPATH=$ICE/vendor_dgl2:$ICE/ms-pred/src:/workspace/site
cd /workspace/work
DS=tims_smoke
stage() { echo; echo "=== $1 ($(date -u +%H:%M:%S))"; }

stage "1 dataset"
python /workspace/make_dataset.py /workspace/in/slim_smoke.parquet $DS --holdout /workspace/in/holdout_ik14.txt --k 64 --sqrt 1 || { echo "STAGE1_FAILED"; exit 1; }

stage "2 generator trees"
t0=$(date +%s)
python -m ms_pred.iceberg.predict_gen --gpu --batch-size 64 --dataset-name $DS --dataset-labels labels.tsv \
  --checkpoint-pth $ICE/ice_ckpt/msg_all/gen/best.ckpt --threshold 0.0 --max-nodes 100 --save-dir results/$DS/preds_100 > /workspace/logs/smoke_predict_gen.log 2>&1 \
  || { tail -n 25 /workspace/logs/smoke_predict_gen.log; echo "STAGE2_FAILED"; exit 2; }
echo "predict_gen seconds $(( $(date +%s) - t0 ))"; ls -la results/$DS/preds_100 | tail -n 5

stage "3 attach targets"
python /workspace/attach_targets.py results/$DS/preds_100/tree_preds.hdf5 $DS results/$DS/preds_100_inten.hdf5 || { echo "STAGE3_FAILED"; exit 3; }

stage "4 flags of the public checkpoint"
FLAGS=$(python /workspace/ckpt_flags.py $ICE/ice_ckpt/tims_ft3/best.ckpt)
echo "FLAGS: $FLAGS"
python /workspace/ckpt_flags.py /workspace/untuned/inten.pt 2>&1 | tail -n 5

T="python -m ms_pred.iceberg.train_inten --gpu --dataset-name $DS --split-name scaf.tsv --magma-dag-folder results/$DS/preds_100_inten.hdf5 --batch-size 32 $FLAGS"

stage "5 public checkpoint evaluated on my preprocessing (recorded val loss 0.157)"
$T --save-dir results/$DS/a_public --test-checkpoint $ICE/ice_ckpt/tims_ft3/best.ckpt > /workspace/logs/smoke_a_public.log 2>&1 \
  || { tail -n 30 /workspace/logs/smoke_a_public.log; echo "STAGE5_FAILED"; exit 5; }
grep -i -E "test_loss|test loss|cos" /workspace/logs/smoke_a_public.log | tail -n 6

stage "6 three epochs from scratch"
t0=$(date +%s)
$T --save-dir results/$DS/b_scratch --num-workers 8 --max-epochs 3 > /workspace/logs/smoke_b_scratch.log 2>&1 \
  || { tail -n 30 /workspace/logs/smoke_b_scratch.log; echo "STAGE6_FAILED"; exit 6; }
echo "train 3 epochs seconds $(( $(date +%s) - t0 ))"
grep -i -E "val_loss|test_loss|epoch" /workspace/logs/smoke_b_scratch.log | tail -n 8
nvidia-smi --query-gpu=memory.used --format=csv,noheader
echo SMOKE_DONE
