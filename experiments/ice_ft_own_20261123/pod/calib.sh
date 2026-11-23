#!/bin/bash
# ICE-FT calibration: which peak preprocessing reproduces the public checkpoint's recorded loss (0.157), and how far
# the un-tuned intensity model of the public base is on timsTOF spectra. Same generator trees for every variant.
export ICE=/workspace/ice/ice_tree/sota
export PYTHONPATH=$ICE/vendor_dgl2:$ICE/ms-pred/src:/workspace/site
cd /workspace/work
python - <<'EOF'
import pathlib
import torch
torch.serialization.add_safe_globals([pathlib.PosixPath])
a = torch.load('/workspace/ice/ice_tree/sota/ice_ckpt/tims_ft3/best.ckpt', map_location='cpu', weights_only=False)
b = torch.load('/workspace/untuned/inten.pt', map_location='cpu', weights_only=False)
ka, kb = set(a['state_dict']), set(b['state_dict'])
print('state dict keys equal:', ka == kb, '| only public', sorted(ka - kb)[:5], '| only untuned', sorted(kb - ka)[:5])
print('shapes equal:', all(a['state_dict'][k].shape == b['state_dict'][k].shape for k in ka & kb), '| source:', str(b.get('source'))[:200])
a['state_dict'] = b['state_dict']
torch.save(a, '/workspace/untuned/inten_lightning.ckpt')      # same wrapper, un-tuned weights: loadable by Lightning
EOF
FLAGS=$(python /workspace/ckpt_flags.py $ICE/ice_ckpt/tims_ft3/best.ckpt 2>/dev/null)
for V in "64 1" "32 1" "128 1" "20 1" "64 0"; do
  set -- $V
  DS=cal_k$1_s$2
  python /workspace/make_dataset.py /workspace/in/slim_smoke.parquet $DS --holdout /workspace/in/holdout_ik14.txt --k $1 --sqrt $2 2>/dev/null | grep -c spectra > /dev/null
  mkdir -p results/$DS
  python /workspace/attach_targets.py results/tims_smoke/preds_100/tree_preds.hdf5 $DS results/$DS/inten.hdf5 > /dev/null 2>&1
  for C in tims_ft3 tims_ft2 untuned; do
    if [ "$C" = "untuned" ]; then CK=/workspace/untuned/inten_lightning.ckpt; else CK=$ICE/ice_ckpt/$C/best.ckpt; fi
    python -m ms_pred.iceberg.train_inten --gpu --dataset-name $DS --split-name scaf.tsv --magma-dag-folder results/$DS/inten.hdf5 --batch-size 32 $FLAGS \
      --save-dir results/$DS/t_$C --test-checkpoint $CK > /workspace/logs/cal_${DS}_$C.log 2>&1
    echo "K=$1 sqrt=$2 $C test_loss $(grep -o 'test_loss *[0-9.]*' /workspace/logs/cal_${DS}_$C.log | tail -n 1 | grep -o '[0-9.]*$')"
  done
done
echo CALIB_DONE
