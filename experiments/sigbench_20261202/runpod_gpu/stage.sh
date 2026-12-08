#!/bin/bash
# Uploads the GPU-check inputs to the pod as tar streams (no local copies) into a /kaggle/input-like tree, links the
# pool into /kaggle/working/work like the 0.465 pipeline does, and verifies every file by sha256 on the pod.
# Usage (from the repo root, Git Bash): bash experiments/sigbench_20261202/runpod_gpu/stage.sh [small|pool|fpnet|spec|verify|all]
set -euo pipefail
cd /c/Users/Arturo/Documents/casmi26
STEP=${1:-all}
PY=.venv/Scripts/python.exe
Z=/c/Users/Arturo/Diplomado/Library/bin/zstd
E=experiments/sigbench_20261202
G=$E/runpod_gpu
SSH=$($PY -B $G/pod_ctl.py sshcmd)
RA=/kaggle/input/casmi26-attributed-v4g-reproduction-assets
FS=/kaggle/input/casmi26-fold-safe-fpnet
IL=/kaggle/input/casmi26-isolayer
CP=/kaggle/input/enveda-CASMI26-molecule-id-mass-spectra
WK=/kaggle/working/work
POOL_LOCAL_AUX="pool_meta.parquet fp_bits.npy train_structs.parquet"
POOL_LOCAL_DL="pool_frag_off.npy train_fp_sel.npy pool_frag_mass.npy pool_fp.npy"
SPEC="spec_meta.parquet spec_off.npy spec_mz.npy spec_it.npy"
FPN="fp_bits.npy fpnet_fold0.pt fpnet_fold1.pt fpnet_fold2.pt fpnet_fold3.pt fpnet_fold4.pt"
t() { echo "$(date -u +%T) $*"; }

if [ "$STEP" = small ] || [ "$STEP" = all ]; then
  t small
  $SSH "mkdir -p $RA/casmi26-v3-models/code $RA/casmi26-v2-pool $FS $IL $CP $WK /root/gpucheck && (command -v zstd >/dev/null || (apt-get update -qq && apt-get install -y -qq zstd >/dev/null)) && zstd --version"
  tar -C $E/data/code -cf - --exclude=__pycache__ casmi | $SSH "tar --no-same-owner -xf - -C $RA/casmi26-v3-models/code"
  tar -C datasets/casmi26-isolayer -cf - code model state | $SSH "tar --no-same-owner -xf - -C $IL && cd $IL/state && gunzip -f btml_truth.txt.gz btml_decoy.txt.gz publicnp.model.gz && ls"
  tar -C data -cf - test.parquet sample_submission.csv | $SSH "tar --no-same-owner -xf - -C $CP"
  tar -C $G -cf - pod_setup.sh pod_run.sh inputs | $SSH "tar --no-same-owner -xf - -C /root/gpucheck && chmod +x /root/gpucheck/*.sh"
fi
if [ "$STEP" = pool ] || [ "$STEP" = all ]; then
  t pool
  tar -C $E/data/aux -cf - $POOL_LOCAL_AUX | $SSH "tar --no-same-owner -xf - -C $RA/casmi26-v2-pool"
  tar -C $E/data/runpod_inputs/pool -cf - $POOL_LOCAL_DL | $Z -T4 -3 -q -c | $SSH "zstd -d -q -c | tar --no-same-owner -xf - -C $RA/casmi26-v2-pool"
  t pool done
fi
if [ "$STEP" = fpnet ] || [ "$STEP" = all ]; then
  t fpnet
  tar -C $E/data/runpod_inputs/fpnet_foldsafe -cf - $FPN | $SSH "tar --no-same-owner -xf - -C $FS"
  t fpnet done
fi
if [ "$STEP" = spec ] || [ "$STEP" = all ]; then
  t spec
  tar -C $E/data/work -cf - $SPEC | $Z -T4 -3 -q -c | $SSH "zstd -d -q -c | tar --no-same-owner -xf - -C $WK"
  $SSH "for f in pool_meta.parquet pool_fp.npy pool_frag_off.npy pool_frag_mass.npy fp_bits.npy train_structs.parquet train_fp_sel.npy; do ln -sfn $RA/casmi26-v2-pool/\$f $WK/\$f; done; ls -la $WK"
  t spec done
fi
if [ "$STEP" = verify ] || [ "$STEP" = all ]; then
  t verify
  L=$G/inputs_sha256.txt
  : > $L
  add() { (cd "$1" && sha256sum -b $3) | sed -E "s#\*# $2/#; s#^\\\\##" >> $L; }
  add $E/data/code/casmi "$RA/casmi26-v3-models/code/casmi" "$(cd $E/data/code/casmi && ls *.py)"
  add datasets/casmi26-isolayer "$IL" "$(cd datasets/casmi26-isolayer && ls code/*.py model/* state/bt_rates.json state/manifest.json)"
  add data "$CP" "test.parquet sample_submission.csv"
  add $E/data/aux "$RA/casmi26-v2-pool" "$POOL_LOCAL_AUX"
  add $E/data/runpod_inputs/pool "$RA/casmi26-v2-pool" "$POOL_LOCAL_DL"
  add $E/data/runpod_inputs/fpnet_foldsafe "$FS" "$FPN"
  add $E/data/work "$WK" "$SPEC"
  add $G/inputs "/root/gpucheck/inputs" "sub40_pre.csv sub400_pre.csv"
  for f in btml_truth.txt btml_decoy.txt publicnp.model; do     # Kaggle hands these over decompressed
    echo "$(gzip -dc datasets/casmi26-isolayer/state/$f.gz | sha256sum | cut -d' ' -f1)  $IL/state/$f" >> $L
  done
  wc -l < $L
  $SSH "sha256sum -c --quiet -" < $L && t "verify PASS: $(wc -l < $L) files"
fi
