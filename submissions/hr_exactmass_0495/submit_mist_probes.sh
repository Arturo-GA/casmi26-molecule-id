#!/bin/bash
# MIST-VOTE probe: ONE submission of the corrected probe (leader protection Q2, margin 0.3) through submit_once.py
# (exclusive lock + ledger), once (a) its smoke run on Kaggle passed validate_probe.py, (b) the daily quota was renewed
# (00:00 UTC) and (c) Kaggle reports at least one submission left. Decided by Arturo on 2026-11-23 ("Sí, solo la 0,3").
#   bash submissions/hr_exactmass_0495/submit_mist_probes.sh
# No retries: a failed call is reported and left for reconciliation. The unprotected probes pushed earlier
# (sw02s v1, sw01s v1) and the corrected one with margin 0.2 are NOT sent by this script.
cd "/c/Kaggle/CASMI 2026" || exit 1
export MSYS_NO_PATHCONV=1 MSYS2_ARG_CONV_EXCL="*" PYTHONUTF8=1
PY=.venv/Scripts/python.exe
KG=.venv/Scripts/kaggle.exe
COMP=enveda-CASMI26-molecule-id-mass-spectra
SLUG=casmi26-c-mist-q2s03-0501
VERSION=${1:-1}
OK=experiments/mist_ft_20261123/results/PROBES_VALIDATED.json
LOG=submissions/hr_exactmass_0495/submit_mist_probes.log
AUTH="Sí, solo la 0,3 (respuesta de Arturo, 23-nov, a: ¿Subo y envío solo la sonda corregida de margen 0,3 cuando Kaggle libere un cupo?)"
say() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $*" | tee -a "$LOG"; }
status() { printf '\n%s Claude (envio programado): %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*" >> experiments/STATUS.txt; }
validated() { $PY -c "import json,sys; d=json.load(open('$OK', encoding='utf-8')); sys.exit(0 if '$SLUG' in d.get('notes', {}) else 1)" 2>/dev/null; }

TARGET=$(date -u -d '2026-11-24 00:02:00' +%s)
say "armed for jarturo/$SLUG v$VERSION: waiting for $(date -u -d @$TARGET +%Y-%m-%dT%H:%M:%SZ) and for the validation marker"
for i in $(seq 1 600); do            # at most ten hours
  [ "$(date -u +%s)" -ge "$TARGET" ] && validated && break
  sleep 60
done
if ! validated; then
  say "no validation marker for $SLUG: nothing sent"
  status "sonda MIST NO enviada: jarturo/$SLUG no tiene marca de validacion ($OK)."
  exit 3
fi

rem=""
for i in $(seq 1 90); do            # read-only checks, at most three hours
  rem=$($KG competitions submission-limits $COMP 2>&1 | grep -o 'Remaining today: [0-9]*' | grep -o '[0-9]*$')
  [ -n "$rem" ] && [ "$rem" -ge 1 ] && break
  say "quota not ready (remaining: '${rem}'); checking again in 2 min"
  sleep 120
done
if [ -z "$rem" ] || [ "$rem" -lt 1 ]; then
  say "quota still not available after three hours: nothing sent"
  status "sonda MIST NO enviada: el cupo no aparecio renovado (ultimo valor leido: '${rem}')."
  exit 4
fi
say "quota ready: $rem remaining"

MSG="MIST-VOTE probe: compliant public base kozykappa 0.501-0.502 (NIST-derived rows of the external library removed) + one final cell. An independent spectrum-to-fingerprint encoder (public MIST checkpoint mist_msg_aug, MIT, trained on MassSpecGym plus simulated spectra; fine-tuned by us on the timsTOF spectra of train.parquet mixed with MassSpecGym, then mixed 50/50 in weight space with the public checkpoint) scores the first 10 candidates of every list. Its best candidate takes the lead when it beats the leader's score by 0.3, except when the leader was inserted by the external spectral-library layer (not present in the list before that layer): those leaders are kept. Then ranks 2-10 are re-ordered by 1/(3+r_list)+0.5/(3+r_voter). Candidate sets unchanged. Pair: 58748075 (same base without the cell)."
NOTES=$($PY -c "import json; d=json.load(open('$OK', encoding='utf-8')); print(d['notes']['$SLUG'])" 2>/dev/null)
status "INTENTO de envio de jarturo/$SLUG v$VERSION (sonda MIST corregida: proteccion Q2, margen 0.3 + cola). Candado y ledger en submissions/hr_exactmass_0495."
$PY -I submissions/hr_exactmass_0495/submit_once.py --kernel "jarturo/$SLUG" --version "$VERSION" --message "$MSG" --authorized-by "$AUTH" --notes "$NOTES" >> "$LOG" 2>&1
rc=$?
say "submit_once $SLUG -> exit $rc"
status "resultado del envio de jarturo/$SLUG v$VERSION: codigo $rc (0 = aceptado por Kaggle; ver submit_ledger.json). Sin reintentos."
$KG competitions submissions $COMP 2>&1 | grep -v outdated | head -n 4 | cut -c1-60 | tee -a "$LOG"
say "done"
