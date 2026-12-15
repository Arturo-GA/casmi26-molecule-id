#!/bin/bash
# B0 chain on the pod, started after setup.sh. Every step leaves a marker in markers/ and is skipped when its marker
# exists, so the chain can be restarted. Order:
#   featurise real spectra -> smoke -> arms M (seed 0) and M2 (seed 1) on the GPU, while the CPU checks the MassSpecGym
#   duplicates and the 64-peak cut and featurises the simulated spectra -> smoke with simulated rows -> arms MS (seed 0,
#   library without siblings) and MSplus (seed 0, whole library) -> per arm: panel fingerprints (CPU) and FRIGID inputs
#   -> FRIGID in two streams (F1: M, MS, M on 100 of P2; F2: M2, MSplus, MS on 100 of P2). Ends with ALL_DONE.
set -u
W=/workspace/b0; IN=$W/in; PY=$W/env/bin/python
MSG=$W/ref/x_msg_compact/data/compact/msg; INIT=$W/ckpt/mist_msg_aug.ckpt
NP=$(nproc)                                   # nproc shows the host; the container quota is what counts
if [ -r /sys/fs/cgroup/cpu.max ]; then
  q=$(cut -d' ' -f1 /sys/fs/cgroup/cpu.max); p=$(cut -d' ' -f2 /sys/fs/cgroup/cpu.max)
  [ "$q" != max ] && NP=$(( q / p ))
fi
[ "$NP" -lt 3 ] && NP=3
cd $W && mkdir -p markers logs runs io
export PYTHONHASHSEED=0 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
mk() { date -u +%FT%TZ > markers/$1; }
has() { [ -f markers/$1 ]; }
waitm() { until has $1; do has FAIL_$1 && return 1; sleep 15; done; }
note() { echo "$(date -u +%H:%M:%S) $*" >> logs/chain.log; }

has SETUP_DONE || { note "no SETUP_DONE: run setup.sh first"; exit 1; }
note "chain start | cpus $NP"

# 1. real spectra
if ! has FEAT_REAL; then
  note "featurise real start"
  $PY $IN/featurize.py --slim $IN/real_slim.parquet --out feat_real --workers $NP > logs/feat_real.log 2>&1 && mk FEAT_REAL || { mk FAIL_FEAT_REAL; note "featurise real FAILED"; exit 2; }
  note "featurise real done"
fi

# 2. CPU chain in the background: MassSpecGym duplicates, parity of the 64-peak cut, simulated spectra
(
  has CHECK_MSG || { $PY $IN/checks.py msg --panel-fp $IN/panel_fp_check.npy --formulas $IN/panel_formulas.parquet --msg $MSG \
                       --out io/check_msg.json > logs/check_msg.log 2>&1 && mk CHECK_MSG || mk FAIL_CHECK_MSG; }
  if ! has PARITY; then
    { $PY $IN/featurize.py --slim $IN/sim_parity_full.parquet --out feat_par_full --workers 2 --check 200 > logs/feat_par_full.log 2>&1 && \
      $PY $IN/featurize.py --slim $IN/sim_parity_top.parquet --out feat_par_top --workers 2 --check 200 > logs/feat_par_top.log 2>&1 && \
      $PY $IN/checks.py parity --a feat_par_full --b feat_par_top --out io/check_parity.json > logs/check_parity.log 2>&1; } && mk PARITY || mk FAIL_PARITY
  fi
  if ! has FEAT_SIM; then
    note "featurise sim start"
    $PY $IN/featurize.py --slim $IN/sim_slim.parquet --out feat_sim --workers $(( NP - 2 )) > logs/feat_sim.log 2>&1 && mk FEAT_SIM || mk FAIL_FEAT_SIM
    note "featurise sim end"
  fi
) &

# 3. smoke on real data, then helpers
if ! has SMOKE; then
  $PY $IN/train.py --feat feat_real --msg $MSG --init $INIT --out runs/smoke --smoke > logs/train_smoke.log 2>&1 && mk SMOKE || { mk FAIL_SMOKE; note "smoke FAILED"; exit 3; }
fi

fingerprints() {
  local A=$1 CK=runs/$1/best.ckpt
  [ "$A" = Z ] && CK=$INIT
  if ! has FP_$A; then
    CUDA_VISIBLE_DEVICES="" $PY $IN/mist_fp.py --spectra $IN/panel_spectra.parquet --formulas $IN/panel_formulas.parquet --ckpt $CK \
      --out io/fp_$A.npz --workers 2 --threads 2 --no-merged > logs/fp_$A.log 2>&1 && mk FP_$A || { mk FAIL_FP_$A; mk FAIL_GENIN_$A; return 1; }
  fi
  [ "$A" = Z ] && return 0
  if ! has GENIN_$A; then
    { $PY $IN/make_gen_in.py --npz io/fp_$A.npz --formulas $IN/panel_formulas.parquet --variant $A --panels P1,P1b --out io/gen_in_$A.parquet > logs/genin_$A.log 2>&1 && \
      $PY $IN/make_gen_in.py --npz io/fp_$A.npz --formulas $IN/panel_formulas.parquet --variant ${A}_P2 --panels P2 --limit 100 --out io/gen_in_${A}_P2.parquet >> logs/genin_$A.log 2>&1; } \
      && mk GENIN_$A || mk FAIL_GENIN_$A
  fi
}
arm() {   # name seed [extra train.py arguments]
  local A=$1 S=$2
  shift 2
  if ! has TRAIN_$A; then
    note "train $A start"
    $PY $IN/train.py --feat feat_real --msg $MSG --init $INIT --out runs/$A --seed $S "$@" > logs/train_$A.log 2>&1 && [ -f runs/$A/summary.json ] && mk TRAIN_$A || mk FAIL_TRAIN_$A
    note "train $A end"
  fi
  if has TRAIN_$A; then fingerprints $A; else mk FAIL_GENIN_$A; fi
}

fingerprints Z &
arm M 0 &
arm M2 1 &

# 4. arms with simulated spectra, once they are featurised
(
  if waitm FEAT_SIM; then
    has SMOKE_SIM || { $PY $IN/train.py --feat feat_real --msg $MSG --init $INIT --out runs/smoke_sim --smoke --sim-feat feat_sim --sim-libs sim_ms --sim-share 0.25 \
                         > logs/train_smoke_sim.log 2>&1 && mk SMOKE_SIM || mk FAIL_SMOKE_SIM; }
    if has SMOKE_SIM; then
      arm MS 0 --sim-feat feat_sim --sim-libs sim_ms --sim-share 0.25 &
      arm MSplus 0 --sim-feat feat_sim --sim-libs sim_ms,sim_plus --sim-share 0.25 &
      wait
    else
      note "smoke with simulated rows FAILED: MS arms skipped"; mk FAIL_GENIN_MS; mk FAIL_GENIN_MSplus
    fi
  else
    note "simulated spectra not featurised: MS arms skipped"; mk FAIL_GENIN_MS; mk FAIL_GENIN_MSplus
  fi
) &

# 5. FRIGID: token-length model, then two generation streams
has LEN || { $PY $IN/fit_len.py $IN/len_train_smiles.txt io/len.joblib > logs/len.log 2>&1 && mk LEN || mk FAIL_LEN; }
gen() {   # input name (arm, or arm_P2)
  local G=$1 LM=""
  waitm GENIN_${G%_P2} || { note "frigid $G: no input"; return 1; }
  has GEN_$G && return 0
  has LEN && LM="--len-model io/len.joblib"
  note "frigid $G start $LM"
  $PY $IN/frigid_gen.py --inp io/gen_in_$G.parquet --out io/gen_out_$G.jsonl --n 64 --batch 64 $LM > logs/frigid_$G.log 2>&1 && mk GEN_$G || mk FAIL_GEN_$G
  note "frigid $G end"
}
( gen M; gen MS; gen M_P2 ) &
( gen M2; gen MSplus; gen MS_P2 ) &
wait

cd $W && sha256sum io/*.npz io/*.jsonl io/*.json io/*.parquet runs/*/summary.json runs/*/log.jsonl 2>/dev/null > io/SHA256SUMS
note "chain end"
mk ALL_DONE
