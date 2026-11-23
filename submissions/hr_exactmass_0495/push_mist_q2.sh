#!/bin/bash
# MIST-VOTE: push the CORRECTED probe notebook(s) (leader protection Q2) as soon as Kaggle has a free batch GPU
# session. The two unprotected probes pushed at 16:41 UTC hold both sessions while they wait in the queue and the
# client cannot cancel them. One push per notebook, never repeated after a success; no submission is made here.
#   bash submissions/hr_exactmass_0495/push_mist_q2.sh
cd "/c/Kaggle/CASMI 2026" || exit 1
export MSYS_NO_PATHCONV=1 MSYS2_ARG_CONV_EXCL="*" PYTHONUTF8=1
KG=.venv/Scripts/kaggle.exe
H=submissions/hr_exactmass_0495
LOG=$H/push_mist_q2.log
say() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $*" | tee -a "$LOG"; }
# Arturo, 2026-11-23 ("Si, solo la 0,3"): only the corrected probe with margin 0.3 is pushed and submitted.
todo="${1:-kernel_c_0501_mist_q2s03}"
for i in $(seq 1 84); do                       # every 5 minutes, at most 7 hours
  left=""
  for k in $todo; do
    out=$($KG kernels push -p "$H/$k" -t 28800 --accelerator NvidiaTeslaT4 2>&1 | grep -v outdated | tail -n 1)
    if echo "$out" | grep -q "successfully pushed"; then
      say "PUSHED $k: $out"
      printf '\n%s Claude (subida automatica): %s subido y en ejecucion en Kaggle (sonda MIST corregida, proteccion Q2). %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$k" "$out" >> experiments/STATUS.txt
    elif echo "$out" | grep -q "Maximum batch GPU session count"; then
      left="$left $k"
    else                                       # network trouble or another transient answer: try again on the next pass
      say "unexpected answer for $k (will try again): $out"
      left="$left $k"
    fi
  done
  todo=$left
  [ -z "$todo" ] && break
  [ $(( i % 6 )) = 1 ] && say "no free GPU session yet; waiting for:$todo"
  sleep 300
done
say "push loop finished; not pushed:${todo:- none}"
