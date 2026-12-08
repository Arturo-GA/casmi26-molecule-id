#!/bin/bash
# B0: two phases.
#   stage.sh scripts   send the pod scripts (verified by sha256 on the pod) and start, detached, setup.sh followed by
#                      run_all.sh, which waits until the payload has been verified (in/PAYLOAD_OK)
#   stage.sh payload   send the payload written by prepare.py, verify every file by sha256 on the pod, release the chain
# Nothing here carries credentials: the Runpod key stays in pod_ctl.py's memory, Kaggle credentials are never read.
# Usage (repo root, Git Bash): bash experiments/fp_sim_teacher_b0_20261207/runpod/stage.sh scripts|payload
set -euo pipefail
cd /c/Users/Arturo/Documents/casmi26
E=experiments/fp_sim_teacher_b0_20261207
SSH=$(.venv/Scripts/python.exe -B $E/runpod/pod_ctl.py sshcmd)
R=/workspace/b0
PAYLOAD="real_slim.parquet sim_slim.parquet sim_parity_full.parquet sim_parity_top.parquet panel_spectra.parquet panel_formulas.parquet panel_fp_check.npy len_train_smiles.txt"

case "${1:-}" in
scripts)
  (cd $E/pod && sha256sum *.py *.sh) > $E/runpod/SCRIPTS_SHA256
  tar -C $E/pod -cf - $(cd $E/pod && ls *.py *.sh) -C ../runpod SCRIPTS_SHA256 \
    | $SSH "mkdir -p $R/in $R/logs && tar --no-same-owner -xf - -C $R/in && cd $R/in && sha256sum -c --quiet SCRIPTS_SHA256 && sed -i 's/\r\$//' *.sh && chmod +x *.sh && echo 'scripts PASS'"
  $SSH "cd $R && nohup bash -c 'bash $R/in/setup.sh > $R/logs/setup_stdout.log 2>&1; until [ -f $R/in/PAYLOAD_OK ]; do sleep 15; done; bash $R/in/run_all.sh > $R/logs/run_all_stdout.log 2>&1' > /dev/null 2>&1 < /dev/null &"
  echo "setup started $(date -u +%H:%M:%SZ)"
  ;;
payload)
  (cd $E/payload && sha256sum $PAYLOAD) > $E/runpod/PAYLOAD_SHA256
  t0=$(date +%s)
  tar -C $E/payload -cf - $PAYLOAD -C ../runpod PAYLOAD_SHA256 \
    | $SSH "tar --no-same-owner -xf - -C $R/in && cd $R/in && sha256sum -c --quiet PAYLOAD_SHA256 && date -u +%FT%TZ > PAYLOAD_OK && echo 'payload PASS'"
  echo "payload sent in $(( $(date +%s) - t0 )) s ($(du -cm $(for f in $PAYLOAD; do echo $E/payload/$f; done) | tail -1 | cut -f1) MB)"
  ;;
*)
  echo "usage: stage.sh scripts|payload"; exit 2;;
esac
