#!/bin/bash
# MIST-VOTE probe (margin 0.3, protection Q2): after the push loop reports the upload, wait for the Kaggle run to
# finish, download its small outputs and run the validator. The validator writes the marker that the submit script
# waits for ONLY when every check passes; any failure here ends without a marker, so nothing is submitted.
#   bash submissions/hr_exactmass_0495/after_push_validate.sh
cd "/c/Kaggle/CASMI 2026" || exit 1
export MSYS_NO_PATHCONV=1 MSYS2_ARG_CONV_EXCL="*" PYTHONUTF8=1
PY=.venv/Scripts/python.exe
KG=.venv/Scripts/kaggle.exe
H=submissions/hr_exactmass_0495
SLUG=casmi26-c-mist-q2s03-0501
NAME=mist_q2s03_v1
EXPECTED=experiments/mist_ft_20261123/results/cell_test/K_M050_q2_swapsafe_0.3.csv
LOG=$H/after_push_validate.log
say() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $*" | tee -a "$LOG"; }

say "waiting for the upload of $SLUG"
for i in $(seq 1 480); do grep -q "PUSHED kernel_c_0501_mist_q2s03" $H/push_mist_q2.log 2>/dev/null && break; sleep 60; done
grep -q "PUSHED kernel_c_0501_mist_q2s03" $H/push_mist_q2.log 2>/dev/null || { say "the notebook was never uploaded: nothing validated"; exit 2; }
say "uploaded; waiting for the run to finish"
st=""
for i in $(seq 1 240); do               # every 150 s, at most ten hours
  st=$($KG kernels status jarturo/$SLUG 2>&1 | grep -o 'KernelWorkerStatus\.[A-Z_]*')
  case "$st" in
    *COMPLETE*) break ;;
    *ERROR*|*CANCEL*) say "run ended as $st: nothing validated"; exit 3 ;;
  esac
  sleep 150
done
case "$st" in *COMPLETE*) ;; *) say "run not finished after ten hours (last status: $st)"; exit 4 ;; esac
say "run COMPLETE; fetching outputs"
$PY -I -X utf8 $H/fetch_probe.py jarturo/$SLUG $NAME >> "$LOG" 2>&1 || { say "fetch_probe failed"; exit 5; }
$PY -I -X utf8 $H/mist/validate_probe.py jarturo/$SLUG $NAME $EXPECTED 2 >> "$LOG" 2>&1
rc=$?
say "validate_probe exit $rc (0 = every check passed and the marker was written)"
printf '\n%s Claude (validacion automatica): corrida de humo de jarturo/%s COMPLETE; validate_probe termino con codigo %s (0 = todas las comprobaciones pasan y queda la marca para el envio; otro valor = NO se envia). Detalle en %s.\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$SLUG" "$rc" "$LOG" >> experiments/STATUS.txt
exit $rc
