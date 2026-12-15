#!/bin/bash
# C0 chain on the pod (PROTOCOL 4-7 and its addenda), started by stage.sh after setup.sh and the verified payload.
# Every step leaves a marker in markers/ and is skipped when its marker exists, so the chain can be restarted after a
# fix (the FAIL_* marker of the failed step is removed by hand first). Order:
#   1  checks: Z loads strictly in ms-pred e2fc3a9 (sha256 as verified locally); the runner (positive) and its copy
#      (negative) score 4 validation items each with Z, every candidate scored
#   2  GPU, in the background: Z scored on every set (val, decide, other, wide; positive and negative)
#   3  CPU: decoy map; pilot dataset = first 1000 units -> MAGMa -> subformulae + intensities; rates -> N = units that
#      fit in 2 h of MAGMa and 0.5 h of subformulae + intensities (factor 0.85; all units if they fit)
#   4  CPU: dataset and MAGMa of the N units; meanwhile, on the pilot data, the smoke runs (joint, then contrastive
#      from it) and runner checks (positive and negative) of the smoke checkpoint
#   5  CPU: subformulae and intensities of the N units
#   6  GPU: A (seed 0) and A2 (seed 1) from Z, <= 3 h each; in parallel when two fit in GPU memory (smoke peak x 2 x 2
#      + 1 GB <= GPU memory), else A first and A2 next to AC
#   7  GPU: AC from A (contrastive, <= 1.5 h); meanwhile A scored on validation
#   8  AC scored on validation; choose_c.py fixes C (A or AC) and C2 (A2 or AC2) before any panel is scored with them
#   9  C scored on decide, other and wide; A2 on validation (reported only); if C = AC: AC2 from A2 (<= 1.5 h)
#  10  C2 scored on decide and other; SHA256SUMS; ALL_DONE (CHAIN_STOPPED if the chain ends any other way)
set -u
W=/workspace/c0; IN=$W/in; M=/workspace/ms-pred; PY=$M/.venv/bin/python; PKG=$IN/casmi26-glacier
Z=$PKG/ckpt/glacier.pt; ZSHA=9192e4c2eeafe83317d5a2c2641e1fc4d68934488757a4faafeb66f2ab397a12
D=data/spec_datasets
NP=$(nproc)                                   # nproc shows the host; the container quota is what counts
if [ -r /sys/fs/cgroup/cpu.max ]; then        # cgroup v2
  q=$(cut -d' ' -f1 /sys/fs/cgroup/cpu.max); p=$(cut -d' ' -f2 /sys/fs/cgroup/cpu.max)
  [ "$q" != max ] && NP=$(( q / p ))
elif [ -r /sys/fs/cgroup/cpu/cpu.cfs_quota_us ]; then   # cgroup v1 (this pod: 1020000 / 100000 = 10)
  q=$(cat /sys/fs/cgroup/cpu/cpu.cfs_quota_us); p=$(cat /sys/fs/cgroup/cpu/cpu.cfs_period_us)
  [ "$q" -gt 0 ] && NP=$(( q / p ))
fi
[ "$NP" -lt 3 ] && NP=3
mkdir -p $W/markers $W/logs $W/runs $W/io
export PYTHONHASHSEED=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mk() { date -u +%FT%TZ > $W/markers/$1; }
has() { [ -f $W/markers/$1 ]; }
note() { echo "$(date -u +%H:%M:%S) $*" >> $W/logs/chain.log; }
jget() { $PY -c "import json, sys; print(json.load(open(sys.argv[1]))[sys.argv[2]])" "$1" "$2"; }
trap 'has ALL_DONE || mk CHAIN_STOPPED' EXIT

has SETUP_DONE || { note "no SETUP_DONE: run setup.sh first"; exit 1; }
[ -f $IN/PAYLOAD_OK ] || { note "no PAYLOAD_OK"; exit 1; }
rm -f $W/markers/CHAIN_STOPPED
note "chain start | cpus $NP | $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"
cd $M

# 1. checks
if ! has CHECKS; then
  { $PY $IN/checks.py z --z $Z --sha $ZSHA --val-pos $IN/runner_val_pos.json --val-neg $IN/runner_val_neg.json --out $W/io/check_z.json && \
    $PY $PKG/gl_runner.py $PKG $W/io/tiny_pos.json $W/io/tiny_pos_Z.json --site none --device cuda --ckpt $Z && \
    $PY $IN/gl_runner_neg.py $PKG $W/io/tiny_neg.json $W/io/tiny_neg_Z.json --site none --device cuda --ckpt $Z && \
    $PY $IN/checks.py scores --out $W/io/tiny_pos_Z.json --min-cover 1.0 && \
    $PY $IN/checks.py scores --out $W/io/tiny_neg_Z.json --min-cover 1.0; } > $W/logs/checks.log 2>&1 \
    && mk CHECKS || { mk FAIL_CHECKS; note "checks FAILED"; exit 2; }
  note "checks pass"
fi

# 2. Z on every set, in the background
score() {   # arm checkpoint set mode
  local A=$1 CK=$2 S=$3 MD=$4 R=$PKG/gl_runner.py
  [ "$MD" = neg ] && R=$IN/gl_runner_neg.py
  has SCORE_${A}_${S}_${MD} && return 0
  $PY $R $PKG $IN/runner_${S}_${MD}.json $W/io/score_${A}_${S}_${MD}.json --site none --device cuda --ckpt $CK --threads 2 \
      > $W/logs/score_${A}_${S}_${MD}.log 2>&1 \
    && $PY $IN/checks.py scores --out $W/io/score_${A}_${S}_${MD}.json --min-cover 0.98 >> $W/logs/score_${A}_${S}_${MD}.log 2>&1 \
    && mk SCORE_${A}_${S}_${MD} || { mk FAIL_SCORE_${A}_${S}_${MD}; note "score $A $S $MD FAILED"; return 1; }
}
score_sets() {   # arm checkpoint set...
  local A=$1 CK=$2 S
  shift 2
  for S in "$@"; do score $A $CK $S pos; score $A $CK $S neg; done
}
( score_sets Z $Z val decide other wide; note "Z scored" ) &
PZ=$!

# 3. decoy map; pilot; N
if ! has DECOYS; then
  $PY $IN/build_decoys.py --decoys $IN/decoys.parquet --out $W/io/decoys.hdf5 > $W/logs/decoys.log 2>&1 && mk DECOYS \
    || { mk FAIL_DECOYS; note "decoys FAILED"; }
fi
magma() {   # dataset
  $PY src/ms_pred/magma/run_magma.py --spectra-dir $D/$1/spec_files.hdf5 --output-dir $D/$1/magma_outputs \
    --spec-labels $D/$1/labels.tsv --max-peaks 50 --ppm-diff 20 --workers $NP
}
forms() {   # dataset
  mkdir -p $D/$1/subformulae
  $PY data_scripts/forms/01_assign_subformulae.py --data-dir $D/$1 --labels-file $D/$1/labels.tsv --use-all \
      --output-dir-name no_subform.hdf5 --num-workers $NP && \
  $PY data_scripts/dag/add_dag_intens.py --pred-dag-path $D/$1/magma_outputs/magma_tree.hdf5 \
      --true-dag-path $D/$1/subformulae/no_subform.hdf5 --out-dag-path $D/$1/magma_outputs/magma_tree_with_inten.hdf5 \
      --num-workers $NP --magma-output
}
if ! has PILOT; then
  note "pilot start"
  $PY $IN/build_dataset.py --spectra $IN/train_spectra.parquet --name c0_pilot --max-order 1000 > $W/logs/pilot.log 2>&1 \
    || { mk FAIL_PILOT; note "pilot dataset FAILED"; exit 3; }
  t0=$(date +%s)
  magma c0_pilot >> $W/logs/pilot.log 2>&1 && [ -s $D/c0_pilot/magma_outputs/magma_tree.hdf5 ] \
    || { mk FAIL_PILOT; note "pilot MAGMa FAILED"; exit 3; }
  t1=$(date +%s)
  forms c0_pilot >> $W/logs/pilot.log 2>&1 && [ -s $D/c0_pilot/magma_outputs/magma_tree_with_inten.hdf5 ] \
    || { mk FAIL_PILOT; note "pilot subformulae/intensities FAILED"; exit 3; }
  t2=$(date +%s)
  $PY - $t0 $t1 $t2 $NP $IN/train_spectra.parquet $D/c0_pilot/build.json > $W/io/magma_plan.json <<'EOF' || { mk FAIL_PILOT; exit 3; }
import json
import sys
import pyarrow.compute as pc
import pyarrow.parquet as pq
t0, t1, t2, npc = (int(x) for x in sys.argv[1:5])
total = int(pc.max(pq.read_table(sys.argv[5], columns=['order'])['order']).as_py()) + 1
pilot = json.load(open(sys.argv[6]))['units']
rm, rf = pilot / max(1, t1 - t0), pilot / max(1, t2 - t1)
n = min(total, int(0.85 * min(rm * 7200, rf * 1800)))
print(json.dumps(dict(pilot_units=pilot, magma_seconds=t1 - t0, forms_seconds=t2 - t1, magma_units_per_s=round(rm, 3),
                      forms_units_per_s=round(rf, 3), cpus=npc, total_units=total, factor=0.85, magma_budget_s=7200,
                      forms_budget_s=1800, N=n)))
EOF
  mk PILOT
  note "pilot done: $(cat $W/io/magma_plan.json)"
fi
N=$(jget $W/io/magma_plan.json N)

# 4. MAGMa of the N units in the background; smoke runs on the pilot data
main_magma() {
  has MAGMA && return 0
  note "MAGMa start, N=$N"
  { $PY $IN/build_dataset.py --spectra $IN/train_spectra.parquet --name c0 --max-order $N && \
    timeout -s INT 10800 $PY src/ms_pred/magma/run_magma.py --spectra-dir $D/c0/spec_files.hdf5 --output-dir $D/c0/magma_outputs \
      --spec-labels $D/c0/labels.tsv --max-peaks 50 --ppm-diff 20 --workers $NP; } > $W/logs/magma.log 2>&1 \
    && [ -s $D/c0/magma_outputs/magma_tree.hdf5 ] && mk MAGMA || { mk FAIL_MAGMA; note "MAGMa FAILED"; return 1; }
  note "MAGMa done"
}
main_magma &
PM=$!
if ! has SMOKE; then
  note "smoke start"
  { $PY $IN/train_ft.py --data c0_pilot --init $Z --out $W/runs/smoke --seed 0 --lr 2e-4 --batch-size 32 --max-hours 0.25 \
      --workers 2 --smoke && \
    $PY $IN/train_ft.py --data c0_pilot --init $W/runs/smoke/runner.pt --out $W/runs/smoke_c --seed 0 --lr 1e-4 --batch-size 16 \
      --max-hours 0.25 --workers 2 --contrastive --decoys $W/io/decoys.hdf5 --smoke && \
    $PY $PKG/gl_runner.py $PKG $W/io/tiny_pos.json $W/io/tiny_pos_smoke.json --site none --device cuda --ckpt $W/runs/smoke_c/runner.pt && \
    $PY $IN/gl_runner_neg.py $PKG $W/io/tiny_neg.json $W/io/tiny_neg_smoke.json --site none --device cuda --ckpt $W/runs/smoke_c/runner.pt && \
    $PY $IN/checks.py scores --out $W/io/tiny_pos_smoke.json --min-cover 1.0 && \
    $PY $IN/checks.py scores --out $W/io/tiny_neg_smoke.json --min-cover 1.0; } > $W/logs/smoke.log 2>&1 \
    && mk SMOKE || { mk FAIL_SMOKE; note "smoke FAILED (MAGMa goes on)"; }
  note "smoke end"
fi
wait $PM
has SMOKE || { note "stop: smoke failed"; exit 4; }
has MAGMA || { note "stop: MAGMa failed"; exit 4; }

# 5. subformulae and intensities of the N units
if ! has FORMS; then
  note "subformulae/intensities start"
  forms c0 > $W/logs/forms.log 2>&1 && [ -s $D/c0/magma_outputs/magma_tree_with_inten.hdf5 ] && mk FORMS \
    || { mk FAIL_FORMS; note "subformulae/intensities FAILED"; exit 5; }
  cp $D/c0/build.json $W/io/build_c0.json
  note "subformulae/intensities done"
fi

# 6. A and A2
train() {   # arm seed init lr batch hours workers [extra train_ft.py arguments]
  local A=$1 S=$2 I=$3 LR=$4 B=$5 H=$6 K=$7
  shift 7
  has TRAIN_$A && return 0
  note "train $A start (loader workers $K)"
  $PY $IN/train_ft.py --data c0 --init $I --out $W/runs/$A --seed $S --lr $LR --batch-size $B --max-hours $H --workers $K "$@" \
    > $W/logs/train_$A.log 2>&1 && [ -s $W/runs/$A/runner.pt ] && mk TRAIN_$A || { mk FAIL_TRAIN_$A; note "train $A FAILED"; return 1; }
  note "train $A end"
}
GPU_GB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n 1 | awk '{print int($1/1024)}')
SMK=$(jget $W/runs/smoke/summary.json max_mem_gb)
PAR=$($PY -c "import sys; print(int(2 * 2 * float(sys.argv[1]) + 1 <= float(sys.argv[2])))" $SMK $GPU_GB)
HALF=$(( (NP - 2) / 2 )); [ $HALF -lt 1 ] && HALF=1; [ $HALF -gt 8 ] && HALF=8
FULL=$(( NP - 2 )); [ $FULL -lt 1 ] && FULL=1; [ $FULL -gt 12 ] && FULL=12
echo "{\"gpu_gb\": $GPU_GB, \"smoke_peak_gb\": $SMK, \"parallel\": $PAR, \"workers_half\": $HALF, \"workers_full\": $FULL, \"N\": $N}" > $W/io/schedule.json
note "GPU $GPU_GB GB, smoke peak $SMK GB -> A and A2 in parallel: $PAR"
if [ "$PAR" = 1 ]; then
  train A 0 $Z 2e-4 32 3 $HALF & P1=$!
  train A2 1 $Z 2e-4 32 3 $HALF & P2=$!
  wait $P1 $P2
else
  train A 0 $Z 2e-4 32 3 $FULL
fi
has TRAIN_A || { note "stop: A failed"; exit 6; }

# 7. AC from A; A on validation
CTR="--contrastive --decoys $W/io/decoys.hdf5"
PA2=""
if [ "$PAR" = 1 ]; then
  train AC 0 $W/runs/A/runner.pt 1e-4 16 1.5 $FULL $CTR & PAC=$!
else
  train AC 0 $W/runs/A/runner.pt 1e-4 16 1.5 $HALF $CTR & PAC=$!
  train A2 1 $Z 2e-4 32 3 $HALF & PA2=$!
fi
score A $W/runs/A/runner.pt val pos
score A $W/runs/A/runner.pt val neg
wait $PAC
if has TRAIN_AC; then
  score AC $W/runs/AC/runner.pt val pos
  score AC $W/runs/AC/runner.pt val neg
fi

# 8. choice of C and C2 (validation only)
if ! has CHOICE; then
  $PY $IN/choose_c.py --truth $IN/val_truth.json --io $W/io --out $W/io/choice.json > $W/logs/choice.log 2>&1 && mk CHOICE \
    || { mk FAIL_CHOICE; note "choice FAILED"; exit 8; }
fi
C=$(jget $W/io/choice.json C)
C2=$(jget $W/io/choice.json C2)
note "choice: C=$C C2=$C2 | $(tail -n 1 $W/logs/choice.log)"

# 9. C on the panels; A2 on validation (reported only); AC2 if C = AC
( score_sets $C $W/runs/$C/runner.pt decide other wide; note "C scored" ) &
PC=$!
[ -n "$PA2" ] && wait $PA2
if has TRAIN_A2; then
  score A2 $W/runs/A2/runner.pt val pos
  score A2 $W/runs/A2/runner.pt val neg
  [ "$C" = AC ] && train AC2 1 $W/runs/A2/runner.pt 1e-4 16 1.5 $FULL $CTR
fi

# 10. C2 on the panels; checksums
has TRAIN_$C2 && score_sets $C2 $W/runs/$C2/runner.pt decide other
wait $PC $PZ
cd $W
ls io/*.json io/decoys.hdf5.json runs/*/summary.json runs/*/logs/version_*/metrics.csv runs/$C/runner.pt runs/$C2/runner.pt 2>/dev/null \
  | sort -u | xargs sha256sum > io/SHA256SUMS
mk ALL_DONE
note "ALL_DONE"
