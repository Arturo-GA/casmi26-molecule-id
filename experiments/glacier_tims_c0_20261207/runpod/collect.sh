#!/bin/bash
# C0: watch the pod, download every result as soon as its marker exists (verified by sha256), and after ALL_DONE
# download the remaining outputs and the runner checkpoints of C and C2, then delete the pod and confirm it through the
# API. If the chain stops early (CHAIN_STOPPED or FAIL_SETUP) it downloads the logs and stops watching WITHOUT deleting
# the pod (to investigate; the local guard and the pod's own 16 h timer cap the cost). Same on lost contact.
# Usage (repo root, Git Bash): bash experiments/glacier_tims_c0_20261207/runpod/collect.sh
set -uo pipefail
cd /c/Users/Arturo/Documents/casmi26
E=experiments/glacier_tims_c0_20261207
CTL=".venv/Scripts/python.exe -B $E/runpod/pod_ctl.py"
O=$E/pod_out
mkdir -p $O
SSH=$($CTL sshcmd) || { echo "no ssh endpoint"; exit 1; }
fetch() {   # paths relative to /workspace/c0 -> $O, verified by sha256
  $SSH "cd /workspace/c0 && sha256sum $* > /tmp/fetch.sha && tar -cf - $* -C /tmp fetch.sha" 2>/dev/null | tar --no-same-owner -xf - -C $O \
    && (cd $O && sha256sum -c --quiet fetch.sha)
}
got() { [ -f $O/.got_$1 ]; }
fails=0
done_all=0
for i in $(seq 1 400); do
  st=$($SSH "printf 'up '; ls /workspace/c0/markers 2>/dev/null | tr '\n' ' '" 2>/dev/null)   # 'up' = contact, even with no marker yet
  if [ "${st:0:2}" != up ]; then
    fails=$((fails + 1)); echo "$(date -u +%H:%M:%SZ) no contact ($fails)"
    [ $fails -ge 10 ] && { echo "no contact 10 times in a row: stop watching (pod NOT deleted here)"; break; }
    sleep 120; continue
  fi
  fails=0
  echo "$(date -u +%H:%M:%SZ) $st"
  for F in $st; do
    case $F in
      SETUP_DONE) got setup || { fetch logs/setup.log && touch $O/.got_setup && echo "  setup: $(grep -m1 'env ok' $O/logs/setup.log | cut -c1-300)"; };;
      CHECKS) got checks || { fetch io/check_z.json logs/checks.log && touch $O/.got_checks && echo "  checks downloaded"; };;
      PILOT) got pilot || { fetch io/magma_plan.json logs/pilot.log && touch $O/.got_pilot && echo "  plan: $(cat $O/io/magma_plan.json)"; };;
      SMOKE) got smoke || { fetch runs/smoke/summary.json runs/smoke_c/summary.json logs/smoke.log && touch $O/.got_smoke && echo "  smoke downloaded"; };;
      MAGMA) got magma || { fetch logs/magma.log && touch $O/.got_magma && echo "  MAGMa log downloaded"; };;
      FORMS) got forms || { fetch io/build_c0.json logs/forms.log && touch $O/.got_forms && echo "  subformulae/intensities: $(cat $O/io/build_c0.json | tr -d '\n' | cut -c1-200)"; };;
      TRAIN_*) A=${F#TRAIN_}; got train_$A || { fetch runs/$A/summary.json logs/train_$A.log io/schedule.json && touch $O/.got_train_$A && echo "  train $A downloaded"; };;
      SCORE_*) T=${F#SCORE_}; got score_$T || { fetch io/score_$T.json io/score_$T.json.meta.json logs/score_$T.log && touch $O/.got_score_$T && echo "  score $T downloaded"; };;
      CHOICE) got choice || { fetch io/choice.json logs/choice.log && touch $O/.got_choice && echo "  choice: $(tail -n 1 $O/logs/choice.log)"; };;
      FAIL_*) got $F || { echo "  FAILED: $F"; touch $O/.got_$F; };;
    esac
  done
  case " $st " in *" CHAIN_STOPPED "*|*" FAIL_SETUP "*)
    fetch $($SSH "cd /workspace/c0 && find markers logs io -maxdepth 1 -type f -size -20M" | tr '\n' ' ')
    echo "  chain stopped early: logs downloaded, pod NOT deleted (investigate)"; break;;
  esac
  case " $st " in *" ALL_DONE "*)
    files=$($SSH "cd /workspace/c0 && awk '{print \$2}' io/SHA256SUMS | sed 's/^\*//'; find markers logs -type f" | sort -u | tr '\n' ' ')
    if [ -n "$files" ] && fetch $files io/SHA256SUMS; then
      done_all=1; echo "  final outputs and checkpoints downloaded ($(echo $files | wc -w) files)"
    else
      echo "  final download failed; retrying next round"; sleep 60; continue
    fi
    break;;
  esac
  sleep 180
done
if [ $done_all = 1 ]; then
  $CTL finish 2>&1 | tail -n 1
  $CTL status 2>&1 | tail -n 1
fi
echo "COLLECT_END done_all=$done_all $(date -u +%Y-%m-%dT%H:%M:%SZ)"
