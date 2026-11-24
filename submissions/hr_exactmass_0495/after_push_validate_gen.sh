#!/bin/bash
# GEN-INSERT on the public 0.509 base: wait for the Kaggle commit run of the notebook, download its small outputs and
# run the validator. Nothing is submitted here.
#   bash submissions/hr_exactmass_0495/after_push_validate_gen.sh SLUG NAME KERNEL_DIR [CONTROL|none]
cd "/c/Kaggle/CASMI 2026" || exit 1
export MSYS_NO_PATHCONV=1 MSYS2_ARG_CONV_EXCL="*" PYTHONUTF8=1
PY=.venv/Scripts/python.exe
KG=.venv/Scripts/kaggle.exe
H=submissions/hr_exactmass_0495
SLUG=${1:?slug}
NAME=${2:?name}
KDIR=${3:?kernel dir}
CONTROL=${4:-none}
LOG=$H/after_push_validate_gen.log
say() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $*" | tee -a "$LOG"; }

say "waiting for the run of jarturo/$SLUG"
st=""
for i in $(seq 1 200); do               # every 2 minutes, at most ~6.5 hours
  st=$($KG kernels status jarturo/$SLUG 2>&1 | grep -o 'KernelWorkerStatus\.[A-Z_]*')
  case "$st" in
    *COMPLETE*) break ;;
    *ERROR*|*CANCEL*) say "run ended as $st: nothing validated"; exit 3 ;;
  esac
  sleep 120
done
case "$st" in *COMPLETE*) ;; *) say "run not finished (last status: $st)"; exit 4 ;; esac
say "run COMPLETE; fetching outputs"
$PY -I -X utf8 $H/fetch_probe.py jarturo/$SLUG $NAME >> "$LOG" 2>&1 || { say "fetch_probe failed"; exit 5; }
$PY -I -X utf8 $H/gen/validate_gen_probe.py jarturo/$SLUG $NAME $KDIR $CONTROL >> "$LOG" 2>&1
rc=$?
say "validate_gen_probe exit $rc (0 = every check passed)"
printf '\n%s Claude (validacion automatica): corrida de prueba de jarturo/%s COMPLETE; validate_gen_probe termino con codigo %s (0 = todas las comprobaciones pasan). Detalle en %s.\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$SLUG" "$rc" "$LOG" >> experiments/STATUS.txt
exit $rc
