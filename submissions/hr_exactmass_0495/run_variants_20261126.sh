#!/bin/bash
# 26-nov: push, validate and submit the five FIX3 variants (experiments/fix3_variants_20261126/PROTOCOL.txt).
# Arturo asked for it explicitly ("Si enviala envia varias igual tenemos 5 submission usa los 5"). At most two Kaggle GPU
# sessions at a time. A variant is submitted only if its smoke run validates; each one at most once (submit_once.py lock).
#   bash submissions/hr_exactmass_0495/run_variants_20261126.sh
cd "/c/Kaggle/CASMI 2026" || exit 1
export MSYS_NO_PATHCONV=1 MSYS2_ARG_CONV_EXCL="*" PYTHONUTF8=1
PY=.venv/Scripts/python.exe
KG=.venv/Scripts/kaggle.exe
H=submissions/hr_exactmass_0495
LOG=$H/run_variants_20261126.log
say() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $*" | tee -a "$LOG"; }
AUTH="Arturo 2026-11-26 ~17:20 UTC: 'Si enviala envia varias igual tenemos 5 submission usa los 5' (reply to: prepare and submit the reproducible variant to measure its cost)"
declare -A SLUG FOLDER NAME GEN MSG VER
add() { SLUG[$1]=$2; FOLDER[$1]=$3; NAME[$1]=$4; GEN[$1]=$5; MSG[$1]=$6; }
COMMON="on our stack FIX3 (public base ishankarnick 0.509 + GEN v1 + three one-line fixes; ref 58860995 = 0.509)."
add R casmi26-v-fix3-repro-0509 kernel_v_0509_fix3_repro v_fix3_repro_v1 yes "REPRO probe $COMMON One change: the virtual-tier channel runs without the third-party scorers and prior that have no published recipe (casmi26-scorer-v2-model, casmi-scorer-x1full, casmi26-vtlp; NEURAL removed, W_LP 0, datasets unmounted). Measures the cost of a fully reproducible final."
add K casmi26-v-fix3-keep1f-0509 kernel_v_0509_fix3_keep1f v_fix3_keep1f_v1 yes "KEEP1F probe $COMMON One change: the public adduct-pattern prior (APRIOR) may change rank 1 (_AP_KEEP1 False, leader protection kept)."
add A casmi26-v-fix3-a1vt-0509 kernel_v_0509_fix3_a1vt v_fix3_a1vt_v1 yes "A1-VT probe $COMMON One change: inside the virtual-tier channel the per-polarity merged FPNet item uses only the spectra of the modal adduct (one line in vt_core.molecule_logits)."
add G casmi26-v-fix3-gen08-0509 kernel_v_0509_fix3_gen08 v_fix3_gen08_v1 yes "GEN08 probe $COMMON One change: the generated structure is inserted only when its Tanimoto to the predicted fingerprint is at least 0.8 (was 0.7)."
add N casmi26-v-fix3-nogen-0509 kernel_v_0509_fix3_nogen v_fix3_nogen_v1 no "NOGEN probe $COMMON One change: no GEN cell (FIX3 without the generated rank-2 structure). Measures the contribution of GEN v1."
QUEUE=(R K A G N)
ACTIVE=()

push_next() {
  local c=${QUEUE[0]}
  local out
  out=$($KG kernels push -p "$H/${FOLDER[$c]}" -t 28800 --accelerator NvidiaTeslaT4 2>&1 | grep -v outdated)
  say "push $c (${SLUG[$c]}): $out"
  local v
  v=$(echo "$out" | grep -o 'Kernel version [0-9]* successfully pushed' | grep -o '[0-9]*')
  if [ -n "$v" ]; then
    VER[$c]=$v; ACTIVE+=("$c"); QUEUE=("${QUEUE[@]:1}")
    return 0
  fi
  return 1
}

process() {
  local c=$1
  local slug=${SLUG[$c]} name=${NAME[$c]} rc1=0 rc2=0 rc3=-
  say "$c COMPLETE: fetching outputs"
  $PY -I -X utf8 $H/fetch_probe.py jarturo/$slug $name >> "$LOG" 2>&1 || { say "$c fetch_probe failed: not submitted"; return; }
  if [ "${GEN[$c]}" = yes ]; then
    $PY -I -X utf8 $H/gen/validate_gen_probe.py jarturo/$slug $name ${FOLDER[$c]} none >> "$LOG" 2>&1; rc1=$?
  fi
  $PY -I -X utf8 $H/check_variant.py $c $name >> "$LOG" 2>&1; rc2=$?
  say "$c validate_gen_probe=$rc1 check_variant=$rc2 (0 = pass)"
  if [ $rc1 -eq 0 ] && [ $rc2 -eq 0 ]; then
    $PY -I -X utf8 $H/submit_once.py --version ${VER[$c]} --kernel jarturo/$slug --api --message "${MSG[$c]}" \
      --authorized-by "$AUTH" --notes "smoke run validated (validate_gen_probe rc $rc1, check_variant rc $rc2); experiments/fix3_variants_20261126/PROTOCOL.txt" >> "$LOG" 2>&1
    rc3=$?
    say "$c submit_once exit $rc3"
  else
    say "$c NOT submitted: validation failed"
  fi
  printf '\n%s Claude (variantes FIX3, automatico): %s = jarturo/%s v%s; validate_gen_probe %s, check_variant %s, submit_once %s (0 = ok; - = no enviado). Detalle en %s.\n' \
    "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$c" "$slug" "${VER[$c]}" "$rc1" "$rc2" "$rc3" "$LOG" >> experiments/STATUS.txt
}

say "start: queue ${QUEUE[*]}"
for i in $(seq 1 400); do                       # every 2 minutes, at most ~13 hours
  while [ ${#ACTIVE[@]} -lt 2 ] && [ ${#QUEUE[@]} -gt 0 ]; do
    push_next || break
  done
  [ ${#ACTIVE[@]} -eq 0 ] && [ ${#QUEUE[@]} -eq 0 ] && break
  NEXT=()
  for c in "${ACTIVE[@]}"; do
    st=$($KG kernels status jarturo/${SLUG[$c]} 2>&1 | grep -o 'KernelWorkerStatus\.[A-Z_]*')
    case "$st" in
      *COMPLETE*) process "$c" ;;
      *ERROR*|*CANCEL*) say "$c run ended as $st: not submitted"
        printf '\n%s Claude (variantes FIX3, automatico): %s = jarturo/%s termino %s; no enviado.\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$c" "${SLUG[$c]}" "$st" >> experiments/STATUS.txt ;;
      *) NEXT+=("$c") ;;
    esac
  done
  ACTIVE=("${NEXT[@]}")
  [ ${#ACTIVE[@]} -eq 0 ] && [ ${#QUEUE[@]} -eq 0 ] && break
  sleep 120
done
say "end: queue ${QUEUE[*]} active ${ACTIVE[*]}"
