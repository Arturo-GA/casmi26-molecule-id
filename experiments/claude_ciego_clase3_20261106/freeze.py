"""Freeze analyst predictions BEFORE any answer is opened.

Usage: python -I freeze.py <workflow_output_file>
Reads the workflow result (predicciones per case), writes predictions/predictions.json and FREEZE.json
with sha256 and UTC time. Refuses to overwrite an existing freeze.
"""
import sys, json, hashlib
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
src = Path(sys.argv[1])
raw = json.loads(src.read_text(encoding='utf-8'))
res = raw.get('result', raw)
pred = res['predicciones']
outdir = HERE / 'predictions'
outdir.mkdir(exist_ok=True)
pf = outdir / 'predictions.json'
fz = HERE / 'FREEZE.json'
if fz.exists():
    sys.exit('FREEZE.json ya existe: no se sobrescribe')
pf.write_text(json.dumps(pred, indent=1, ensure_ascii=False), encoding='utf-8')
info = dict(utc=datetime.now(timezone.utc).isoformat(), cases=sorted(pred), n=len(pred), missing=res.get('faltan', []),
            predictions_sha256=hashlib.sha256(pf.read_bytes()).hexdigest(),
            packets_manifest_sha256=hashlib.sha256((HERE / 'PANEL_MANIFEST.json').read_bytes()).hexdigest(),
            note='Congelado antes de abrir respuestas. Analistas: Claude Opus 5.5, un agente por caso.')
fz.write_text(json.dumps(info, indent=1), encoding='utf-8')
print(json.dumps(info, indent=1))
