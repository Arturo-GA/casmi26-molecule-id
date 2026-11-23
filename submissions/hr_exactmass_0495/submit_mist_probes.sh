#!/bin/bash
# MIST-VOTE probes: wait for the daily reset of the submission quota (00:00 UTC), then ONE submission per probe through
# submit_once.py (exclusive lock + ledger). Requested by Arturo on 2026-11-23 ("Sí, lanza y envía").
#   bash submissions/hr_exactmass_0495/submit_mist_probes.sh
# Nothing is sent unless experiments/mist_ft_20261123/results/PROBES_VALIDATED.json exists (written after the smoke
# runs of both notebooks were checked). No retries: a failed call is reported and left for reconciliation.
cd "/c/Kaggle/CASMI 2026" || exit 1
export MSYS_NO_PATHCONV=1 MSYS2_ARG_CONV_EXCL="*" PYTHONUTF8=1
PY=.venv/Scripts/python.exe
KG=.venv/Scripts/kaggle.exe
COMP=enveda-CASMI26-molecule-id-mass-spectra
OK=experiments/mist_ft_20261123/results/PROBES_VALIDATED.json
LOG=submissions/hr_exactmass_0495/submit_mist_probes.log
AUTH="Sí, lanza y envía (respuesta de Arturo, 23-nov, a: ¿Creo el dataset privado, lanzo las dos sondas MIST y las envío a las 19:00?)"
say() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $*" | tee -a "$LOG"; }
status() { printf '\n%s Claude (envio programado): %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*" >> experiments/STATUS.txt; }

TARGET=$(date -u -d '2026-11-24 00:02:00' +%s)
say "armed: waiting for $(date -u -d @$TARGET +%Y-%m-%dT%H:%M:%SZ)"
while [ "$(date -u +%s)" -lt "$TARGET" ]; do sleep 60; done
[ -f "$OK" ] || { say "no validation marker: nothing sent"; status "sondas MIST NO enviadas: falta la marca de validacion ($OK)."; exit 3; }

rem=""
for i in $(seq 1 90); do            # read-only checks, at most three hours
  rem=$($KG competitions submission-limits $COMP 2>&1 | grep -o 'Remaining today: [0-9]*' | grep -o '[0-9]*$')
  [ -n "$rem" ] && [ "$rem" -ge 2 ] && break
  say "quota not ready (remaining: '${rem}'); checking again in 2 min"
  sleep 120
done
if [ -z "$rem" ] || [ "$rem" -lt 2 ]; then
  say "quota still not available after three hours: nothing sent"
  status "sondas MIST NO enviadas: el cupo no aparecio renovado (ultimo valor leido: '${rem}')."
  exit 4
fi
say "quota ready: $rem remaining"

send() {   # slug margin label
  local slug=$1 margin=$2 label=$3
  local msg="MIST-VOTE probe $label: compliant public base kozykappa 0.501-0.502 (NIST-derived rows of the external library removed) + one final cell. An independent spectrum-to-fingerprint encoder (public MIST checkpoint mist_msg_aug, MIT, trained on MassSpecGym plus simulated spectra; fine-tuned by us on the timsTOF spectra of train.parquet mixed with MassSpecGym, then mixed 50/50 in weight space with the public checkpoint) scores the first 10 candidates of every list. Its best candidate takes the lead when it beats the leader's score by $margin; then ranks 2-10 are re-ordered by 1/(3+r_list)+0.5/(3+r_voter). Candidate sets unchanged. Pair: 58748075 (same base without the cell)."
  local notes
  notes=$($PY -c "import json; d=json.load(open('$OK', encoding='utf-8')); print(d['notes']['$slug'])" 2>/dev/null)
  status "INTENTO de envio de jarturo/$slug v1 (sonda MIST $label, margen $margin). Candado y ledger en submissions/hr_exactmass_0495."
  $PY -I submissions/hr_exactmass_0495/submit_once.py --kernel "jarturo/$slug" --version 1 --message "$msg" --authorized-by "$AUTH" --notes "$notes" >> "$LOG" 2>&1
  local rc=$?
  say "submit_once $slug -> exit $rc"
  status "resultado del envio de jarturo/$slug v1: codigo $rc (0 = aceptado por Kaggle; ver submit_ledger.json). Sin reintentos."
  return $rc
}

send casmi26-c-mist-sw02s-0501 0.2 A
send casmi26-c-mist-sw01s-0501 0.1 B
$KG competitions submissions $COMP 2>&1 | grep -v outdated | head -n 5 | cut -c1-60 | tee -a "$LOG"
say "done"
