#!/bin/bash
# ICE-FT phase 2 (mixed fine-tune): timsTOF spectra of enveda-180 PLUS public-library spectra of the training file
# (natural-product-rich chemistry on QTOF and Orbitrap), so the model learns the instrument without forgetting natural
# products. Reuses the enveda-180 generator trees of the first chain; stops that chain before its own training.
export ICE=/workspace/ice/ice_tree/sota
export PYTHONPATH=$ICE/vendor_dgl2:$ICE/ms-pred/src:/workspace/site
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /workspace/work
E=tims_e180; DS=tims_mix; NLIB=8; CONC=4
stage() { echo; echo "=== $1 ($(date -u +%H:%M:%S))"; }

stage "0 wait for the enveda-180 trees, then stop the first chain"
while [ "$(ls results/$E/preds_p*/DONE 2>/dev/null | wc -l)" -lt 12 ]; do sleep 30; done
pkill -f "bash /workspace/full2.sh" 2>/dev/null; pkill -f "bash /workspace/full.sh" 2>/dev/null
pkill -f "attach_targets.py" 2>/dev/null; pkill -f "ms_pred.iceberg.train_inten" 2>/dev/null
sleep 5; echo "enveda-180 tree parts: $(ls results/$E/preds_p*/DONE | wc -l)"

stage "1 mixed dataset"
if [ ! -f data/spec_datasets/$DS/raw_topk.npz ]; then
  python /workspace/make_dataset.py /workspace/in/slim_full.parquet,/workspace/in/slim_lib.parquet $DS --holdout /workspace/in/holdout_ik14.txt --k 64 --sqrt 1 --workers 48 || { echo STAGE1_FAILED; exit 1; }
fi
python - <<'EOF'
import hashlib
import pandas as pd
d = 'data/spec_datasets/tims_mix/'
lab = pd.read_csv(d + 'labels.tsv', sep='\t')
meta = pd.read_csv(d + 'meta.tsv', sep='\t')
assert (lab.spec.values == meta.spec.values).all()
lib = lab[(~meta.lib.isin(['enveda-180', 'enveda-np-examples'])).values]          # rows of the public libraries: no trees yet
part = lib.inchikey.map(lambda s: int(hashlib.blake2b(s.encode(), digest_size=8).hexdigest(), 16) % 8)
for p in range(8):
    lib[part == p].to_csv(d + f'labels_lib{p:02d}.tsv', sep='\t', index=False)
print('library rows needing trees', len(lib), '| per part', part.value_counts().sort_index().tolist())
EOF

stage "2 generator trees for the library spectra"
t0=$(date +%s); p=0
while [ $p -lt $NLIB ]; do
  for i in $(seq 1 $CONC); do
    [ $p -ge $NLIB ] && break
    P=$(printf "%02d" $p)
    if [ ! -f results/$DS/preds_lib$P/DONE ]; then
      ( python -m ms_pred.iceberg.predict_gen --gpu --batch-size 64 --dataset-name $DS --dataset-labels labels_lib$P.tsv \
          --checkpoint-pth $ICE/ice_ckpt/msg_all/gen/best.ckpt --threshold 0.0 --max-nodes 100 --save-dir results/$DS/preds_lib$P \
          > /workspace/logs/gen_lib$P.log 2>&1 && touch results/$DS/preds_lib$P/DONE ) &
    fi
    p=$(( p + 1 ))
  done
  wait
  echo "library parts done: $(ls results/$DS/preds_lib*/DONE 2>/dev/null | wc -l) of $NLIB after $(( $(date +%s) - t0 )) s"
done
[ "$(ls results/$DS/preds_lib*/DONE 2>/dev/null | wc -l)" = "$NLIB" ] || { tail -n 12 /workspace/logs/gen_lib00.log; echo STAGE2_FAILED; exit 2; }

stage "3 attach targets (enveda-180 + library trees -> one file)"
if [ ! -f results/$DS/ATTACH_DONE ]; then
  mkdir -p results/$DS/all_preds
  i=0; for f in results/$E/preds_p*/tree_preds.hdf5 results/$DS/preds_lib*/tree_preds.hdf5; do ln -sf "$(readlink -f $f)" results/$DS/all_preds/part_$(printf "%02d" $i).hdf5; i=$(( i + 1 )); done
  python /workspace/attach_targets.py "results/$DS/all_preds/part_*.hdf5" $DS results/$DS/preds_inten.hdf5 > /workspace/logs/attach_mix.log 2>&1 \
    && touch results/$DS/ATTACH_DONE || { tail -n 15 /workspace/logs/attach_mix.log; echo STAGE3_FAILED; exit 3; }
fi
tail -n 1 /workspace/logs/attach_mix.log; ls -la results/$DS/preds_inten.hdf5

stage "4 mixed fine-tune from the un-tuned MassSpecGym intensity model"
FLAGS=$(python /workspace/ckpt_flags.py $ICE/ice_ckpt/tims_ft3/best.ckpt 2>/dev/null)
T="python -m ms_pred.iceberg.train_inten --gpu --dataset-name $DS --split-name scaf.tsv --magma-dag-folder results/$DS/preds_inten.hdf5 $FLAGS --init-checkpoint /workspace/untuned/inten.pt --num-workers 32 --max-epochs 14"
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
