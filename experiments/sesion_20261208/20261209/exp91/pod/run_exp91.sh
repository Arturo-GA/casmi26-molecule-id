#!/bin/bash
# EXP91 chain on the pod (after C0's setup.sh): pilot -> N from measured MAGMa rate (80 min budget) -> dataset + MAGMa
# -> subformulae/intensities -> smoke -> train A from the public GLACIER checkpoint (C0 protocol: lr 2e-4, batch 32,
# endpoint lowest val_loss, patience 3) with a 2.5 h cap -> DONE. Markers in /workspace/c0/markers.
set -u
W=/workspace/c0; IN=$W/in; M=/workspace/ms-pred; PY=$M/.venv/bin/python; PKG=$IN/casmi26-glacier
Z=$PKG/ckpt/glacier.pt
D=data/spec_datasets
NP=$(nproc)
if [ -r /sys/fs/cgroup/cpu.max ]; then q=$(cut -d' ' -f1 /sys/fs/cgroup/cpu.max); p=$(cut -d' ' -f2 /sys/fs/cgroup/cpu.max); [ "$q" != max ] && NP=$(( q / p ));
elif [ -r /sys/fs/cgroup/cpu/cpu.cfs_quota_us ]; then q=$(cat /sys/fs/cgroup/cpu/cpu.cfs_quota_us); p=$(cat /sys/fs/cgroup/cpu/cpu.cfs_period_us); [ "$q" -gt 0 ] && NP=$(( q / p )); fi
[ "$NP" -lt 3 ] && NP=3
mkdir -p $W/markers $W/logs $W/runs $W/io
export PYTHONHASHSEED=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mk() { date -u +%FT%TZ > $W/markers/$1; }
has() { [ -f $W/markers/$1 ]; }
note() { echo "$(date -u +%H:%M:%S) $*" >> $W/logs/chain.log; }
trap 'has DONE || mk CHAIN_STOPPED' EXIT
has SETUP_DONE || { note "no SETUP_DONE"; exit 1; }
note "chain start | cpus $NP | $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"
cd $M
magma() { $PY src/ms_pred/magma/run_magma.py --spectra-dir $D/$1/spec_files.hdf5 --output-dir $D/$1/magma_outputs \
    --spec-labels $D/$1/labels.tsv --max-peaks 50 --ppm-diff 20 --workers $NP; }
forms() { mkdir -p $D/$1/subformulae
  $PY data_scripts/forms/01_assign_subformulae.py --data-dir $D/$1 --labels-file $D/$1/labels.tsv --use-all \
      --output-dir-name no_subform.hdf5 --num-workers $NP && \
  $PY data_scripts/dag/add_dag_intens.py --pred-dag-path $D/$1/magma_outputs/magma_tree.hdf5 \
      --true-dag-path $D/$1/subformulae/no_subform.hdf5 --out-dag-path $D/$1/magma_outputs/magma_tree_with_inten.hdf5 \
      --num-workers $NP --magma-output; }
if ! has PILOT; then
  $PY $IN/build_dataset.py --spectra $IN/train_spectra.parquet --name pilot --max-order 2000 > $W/logs/pilot.log 2>&1 || { mk FAIL_PILOT; exit 3; }
  t0=$(date +%s); magma pilot >> $W/logs/pilot.log 2>&1 || { mk FAIL_PILOT; exit 3; }; t1=$(date +%s)
  forms pilot >> $W/logs/pilot.log 2>&1 || { mk FAIL_PILOT; exit 3; }; t2=$(date +%s)
  N=$($PY -c "import sys; tm=max(1,$t1-$t0); tf=max(1,$t2-$t1); print(min(245820, int(0.85*min(2000/tm*4800, 2000/tf*1800))))")
  echo "{\"magma_s\": $((t1-t0)), \"forms_s\": $((t2-t1)), \"N\": $N, \"cpus\": $NP}" > $W/io/plan.json
  mk PILOT; note "pilot: $(cat $W/io/plan.json)"
fi
N=$($PY -c "import json; print(json.load(open('$W/io/plan.json'))['N'])")
if ! has SMOKE; then
  $PY $IN/train_ft.py --data pilot --init $Z --out $W/runs/smoke --seed 0 --lr 2e-4 --batch-size 32 --max-hours 0.2 --workers 4 --smoke \
     > $W/logs/smoke.log 2>&1 && mk SMOKE || { mk FAIL_SMOKE; note "smoke FAILED"; exit 4; }
  note "smoke ok"
fi
if ! has MAGMA; then
  note "MAGMa start N=$N"
  { $PY $IN/build_dataset.py --spectra $IN/train_spectra.parquet --name e91 --max-order $N && \
    timeout -s INT 6600 $PY src/ms_pred/magma/run_magma.py --spectra-dir $D/e91/spec_files.hdf5 --output-dir $D/e91/magma_outputs \
      --spec-labels $D/e91/labels.tsv --max-peaks 50 --ppm-diff 20 --workers $NP; } > $W/logs/magma.log 2>&1 \
    && [ -s $D/e91/magma_outputs/magma_tree.hdf5 ] && mk MAGMA || { mk FAIL_MAGMA; note "MAGMa FAILED"; exit 5; }
  note "MAGMa done"
fi
if ! has FORMS; then
  forms e91 > $W/logs/forms.log 2>&1 && [ -s $D/e91/magma_outputs/magma_tree_with_inten.hdf5 ] && mk FORMS || { mk FAIL_FORMS; note "forms FAILED"; exit 6; }
  cp $D/e91/build.json $W/io/build_e91.json; note "forms done"
fi
if ! has TRAIN_A; then
  note "train A start"
  K=$(( NP - 2 )); [ $K -gt 12 ] && K=12
  $PY $IN/train_ft.py --data e91 --init $Z --out $W/runs/A --seed 0 --lr 2e-4 --batch-size 32 --max-hours 2.5 --workers $K \
    > $W/logs/train_A.log 2>&1 && [ -s $W/runs/A/runner.pt ] && mk TRAIN_A || { mk FAIL_TRAIN_A; note "train A FAILED"; exit 7; }
  note "train A end"
fi
cd $W && sha256sum runs/A/runner.pt io/*.json runs/A/summary.json > io/SHA256SUMS
mk DONE; note DONE
