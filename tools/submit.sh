#!/usr/bin/env bash
# Envia la salida del kernel a la competencia. Uso: bash tools/submit.sh "mensaje"
set -euo pipefail
COMP="enveda-CASMI26-molecule-id-mass-spectra"
KERNEL="jarturo/casmi26-analog-retrieval-cpu"
MSG="${1:-submission}"
kaggle competitions submit -c "$COMP" -k "$KERNEL" -m "$MSG"
sleep 20
kaggle competitions submissions -c "$COMP" | head -5
