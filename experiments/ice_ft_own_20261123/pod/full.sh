#!/bin/bash
# ICE-FT full run: dataset -> generator trees (parts in parallel, restartable) -> targets -> intensity fine-tune that
# starts from the un-tuned MassSpecGym model of the public base and never sees the hold-out molecules.
export ICE=/workspace/ice/ice_tree/sota
export PYTHONPATH=$ICE/vendor_dgl2:$ICE/ms-pred/src:/workspace/site
cd /workspace/work
DS=tims_e180
NPART=12
CONC=6
stage() { echo; echo "=== $1 ($(date -u +%H:%M:%S))"; }

stage "1 dataset"
if [ ! -f data/spec_datasets/$DS/raw_topk.npz ]; then
  python /workspace/make_dataset.py /workspace/in/slim_full.parquet $DS --holdout /workspace/in/holdout_ik14.txt --k 64 --sqrt 1 --workers 48 || { echo STAGE1_FAILED; exit 1; }
fi
python /workspace/split_labels.py $DS $NPART

stage "2 generator trees"
t0=$(date +%s)
p=0
while [ $p -lt $NPART ]; do
  for i in $(seq 1 $CONC); do
    [ $p -ge $NPART ] && break
    P=$(printf "%02d" $p)
    if [ ! -f results/$DS/preds_p$P/DONE ]; then
      ( python -m ms_pred.iceberg.predict_gen --gpu --batch-size 64 --dataset-name $DS --dataset-labels labels_p$P.tsv \
          --checkpoint-pth $ICE/ice_ckpt/msg_all/gen/best.ckpt --threshold 0.0 --max-nodes 100 --save-dir results/$DS/preds_p$P \
          > /workspace/logs/gen_p$P.log 2>&1 && touch results/$DS/preds_p$P/DONE ) &
    fi
    p=$(( p + 1 ))
  done
  wait
  echo "generator parts done so far: $(ls results/$DS/preds_p*/DONE 2>/dev/null | wc -l) of $NPART after $(( $(date +%s) - t0 )) s"
done
[ "$(ls results/$DS/preds_p*/DONE 2>/dev/null | wc -l)" = "$NPART" ] || { tail -n 15 /workspace/logs/gen_p00.log; echo STAGE2_FAILED; exit 2; }

stage "3 attach targets"
if [ ! -f results/$DS/ATTACH_DONE ]; then
  python /workspace/attach_targets.py "results/$DS/preds_p*/tree_preds.hdf5" $DS results/$DS/preds_inten.hdf5 > /workspace/logs/attach.log 2>&1 \
    && touch results/$DS/ATTACH_DONE || { tail -n 15 /workspace/logs/attach.log; echo STAGE3_FAILED; exit 3; }
fi
tail -n 1 /workspace/logs/attach.log; ls -la results/$DS/preds_inten.hdf5

stage "4 fine-tune from the un-tuned MassSpecGym intensity model"
FLAGS=$(python /workspace/ckpt_flags.py $ICE/ice_ckpt/tims_ft3/best.ckpt 2>/dev/null)
echo "FLAGS: $FLAGS"
T="python -m ms_pred.iceberg.train_inten --gpu --dataset-name $DS --split-name scaf.tsv --magma-dag-folder results/$DS/preds_inten.hdf5 $FLAGS --init-checkpoint /workspace/untuned/inten.pt --num-workers 32 --max-epochs 20"
$T --batch-size 64 --grad-accumulate 4 --save-dir results/$DS/run1 > /workspace/logs/train_run1.log 2>&1
rc=$?
if [ $rc -ne 0 ] && ! grep -q "val_loss" /workspace/logs/train_run1.log; then
  echo "first training attempt failed before any validation (rc $rc): retrying with batch 32"
  tail -n 12 /workspace/logs/train_run1.log | cut -c1-300
  $T --batch-size 32 --grad-accumulate 8 --save-dir results/$DS/run1b > /workspace/logs/train_run1b.log 2>&1
  rc=$?
fi
echo "training exit code $rc"
echo FULL_DONE
