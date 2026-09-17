#!/usr/bin/env bash
# Estado y log de la ultima ejecucion del kernel.
set -euo pipefail
KERNEL="jarturo/casmi26-analog-retrieval-cpu"
kaggle kernels status "$KERNEL"
mkdir -p /tmp/casmi_log
kaggle kernels output "$KERNEL" -p /tmp/casmi_log >/dev/null 2>&1 || true
if [ -f /tmp/casmi_log/casmi26-analog-retrieval-cpu.log ]; then
  echo "--- ultimas lineas del log ---"
  python - <<'PY'
import json
for e in json.load(open('/tmp/casmi_log/casmi26-analog-retrieval-cpu.log'))[-40:]:
    print(e.get('data', '').rstrip())
PY
fi
