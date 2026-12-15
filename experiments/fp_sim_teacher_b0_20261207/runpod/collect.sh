#!/bin/bash
# B0: watch the pod, download every result as soon as its marker exists (verified by sha256), and after ALL_DONE
# download the remaining outputs and the best checkpoints of M and MS, then delete the pod and confirm it through the API.
# On lost contact it stops watching WITHOUT deleting (the local guard and the pod's own 9 h timer cap the cost).
# Usage (repo root, Git Bash): bash experiments/fp_sim_teacher_b0_20261207/runpod/collect.sh
set -uo pipefail
cd /c/Users/Arturo/Documents/casmi26
E=experiments/fp_sim_teacher_b0_20261207
CTL=".venv/Scripts/python.exe -B $E/runpod/pod_ctl.py"
O=$E/pod_out
mkdir -p $O
SSH=$($CTL sshcmd) || { echo "no ssh endpoint"; exit 1; }
fetch() {   # paths relative to /workspace/b0 -> $O, verified by sha256
  $SSH "cd /workspace/b0 && sha256sum $* > /tmp/fetch.sha && tar -cf - $* -C /tmp fetch.sha" 2>/dev/null | tar --no-same-owner -xf - -C $O \
    && (cd $O && sha256sum -c --quiet fetch.sha)
}
got() { [ -f $O/.got_$1 ]; }
fails=0
done_all=0
for i in $(seq 1 300); do
  st=$($SSH "printf 'up '; ls /workspace/b0/markers 2>/dev/null | tr '\n' ' '" 2>/dev/null)   # 'up' = contact, even with no marker yet
  if [ "${st:0:2}" != up ]; then
    fails=$((fails + 1)); echo "$(date -u +%H:%M:%SZ) no contact ($fails)"
    [ $fails -ge 10 ] && { echo "no contact 10 times in a row: stop watching (pod NOT deleted here)"; break; }
    sleep 120; continue
  fi
  fails=0
  echo "$(date -u +%H:%M:%SZ) $st"
  for A in M M2 MS MSplus; do
    case " $st " in *" TRAIN_$A "*) got train_$A || { fetch runs/$A/summary.json runs/$A/log.jsonl logs/train_$A.log && touch $O/.got_train_$A && echo "  train $A downloaded"; };; esac
  done
  for A in Z M M2 MS MSplus; do
    case " $st " in *" FP_$A "*) got fp_$A || { fetch io/fp_$A.npz logs/fp_$A.log && touch $O/.got_fp_$A && echo "  fingerprints $A downloaded"; };; esac
  done
  for G in M M2 MS MSplus M_P2 MS_P2; do
    case " $st " in *" GEN_$G "*) got gen_$G || { fetch io/gen_out_$G.jsonl io/gen_in_$G.parquet logs/frigid_$G.log && touch $O/.got_gen_$G && echo "  frigid $G downloaded"; };; esac
  done
  case " $st " in *" CHECK_MSG "*) got msg || { fetch io/check_msg.json && touch $O/.got_msg; };; esac
  case " $st " in *" PARITY "*) got parity || { fetch io/check_parity.json && touch $O/.got_parity; };; esac
  for F in $st; do   # failures are reported once; the chain goes on with the other arms
    case $F in FAIL_*) got $F || { echo "  FAILED: $F"; touch $O/.got_$F; };; esac
  done
  case " $st " in *" FAIL_FEAT_REAL "*|*" FAIL_SMOKE "*)   # run_all.sh stops here and never writes ALL_DONE
    fetch $($SSH "cd /workspace/b0 && find markers logs -type f" | tr '\n' ' ')
    echo "  chain stopped early: logs downloaded, pod NOT deleted (investigate)"; break;;
  esac
  case " $st " in *" ALL_DONE "*)
    # only files that exist (a failed arm leaves no summary or checkpoint); sha256sum takes files, not folders
    files=$($SSH "cd /workspace/b0 && ls -d io/SHA256SUMS io/*.npz io/*.jsonl io/*.json io/*.parquet runs/*/summary.json runs/*/log.jsonl runs/M/best.ckpt runs/MS/best.ckpt 2>/dev/null; find markers logs -type f" | tr '\n' ' ')
    if [ -n "$files" ] && fetch $files; then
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
