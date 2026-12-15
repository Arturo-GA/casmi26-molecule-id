#!/bin/bash
# C0: two phases.
#   stage.sh scripts   send pod/*.py and pod/*.sh (verified by sha256 on the pod) and start, detached, setup.sh followed
#                      by run_all.sh, which waits until the payload has been verified (in/PAYLOAD_OK)
#   stage.sh payload   send the payload (prepare.py + finalize_payload.py outputs and the public casmi26-glacier package
#                      v1 as downloaded), verify every file by sha256 on the pod, release the chain
# Nothing here carries credentials: the Runpod key stays in pod_ctl.py's memory, Kaggle credentials are never read.
# Usage (repo root, Git Bash): bash experiments/glacier_tims_c0_20261207/runpod/stage.sh scripts|payload
set -euo pipefail
cd /c/Users/Arturo/Documents/casmi26
E=experiments/glacier_tims_c0_20261207
SSH=$(.venv/Scripts/python.exe -B $E/runpod/pod_ctl.py sshcmd)
R=/workspace/c0

case "${1:-}" in
scripts)
  (cd $E/pod && sha256sum *.py *.sh) > $E/runpod/SCRIPTS_SHA256
  tar -C $E/pod -cf - $(cd $E/pod && ls *.py *.sh) -C ../runpod SCRIPTS_SHA256 \
    | $SSH "mkdir -p $R/in $R/logs $R/markers && tar --no-same-owner -xf - -C $R/in && cd $R/in && sha256sum -c --quiet SCRIPTS_SHA256 && sed -i 's/\r\$//' *.sh && chmod +x *.sh && echo 'scripts PASS'"
  # setsid -f: the chain runs in its own session, so ssh returns at once (with nohup + & alone it held the channel open)
  timeout 60 $SSH "cd $R && setsid -f nohup bash -c 'bash $R/in/setup.sh > $R/logs/setup_stdout.log 2>&1; until [ -f $R/in/PAYLOAD_OK ]; do sleep 15; done; bash $R/in/run_all.sh > $R/logs/run_all_stdout.log 2>&1' > /dev/null 2>&1 < /dev/null" || echo "start command returned $? (check the pod)"
  echo "setup started $(date -u +%H:%M:%SZ)"
  ;;
payload)
  (cd $E/payload && find . -type f \( -name train_spectra.parquet -o -name decoys.parquet -o -name val_truth.json \
      -o -name 'runner_*_pos.json' -o -name 'runner_*_neg.json' -o -path './casmi26-glacier/*' \) | sed 's|^\./||' | sort) \
    > $E/runpod/PAYLOAD_LIST
  (cd $E/payload && sha256sum $(cat ../runpod/PAYLOAD_LIST)) > $E/runpod/PAYLOAD_SHA256
  t0=$(date +%s)
  $SSH "mkdir -p $R/in && cat > $R/in/PAYLOAD_SHA256" < $E/runpod/PAYLOAD_SHA256
  (cd $E/payload && tar -cf - -T ../runpod/PAYLOAD_LIST) \
    | $SSH "tar --no-same-owner -xf - -C $R/in && cd $R/in && sha256sum -c --quiet PAYLOAD_SHA256 && date -u +%FT%TZ > PAYLOAD_OK && echo 'payload PASS'"
  echo "payload sent in $(( $(date +%s) - t0 )) s ($(cd $E/payload && du -cm $(cat ../runpod/PAYLOAD_LIST) | tail -1 | cut -f1) MB, $(wc -l < $E/runpod/PAYLOAD_LIST) files)"
  ;;
*)
  echo "usage: stage.sh scripts|payload"; exit 2;;
esac
