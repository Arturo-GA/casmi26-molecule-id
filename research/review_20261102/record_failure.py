"""Record observed Kaggle failure without changing frozen scientific artifacts."""
import json
from pathlib import Path
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[2]
V3 = ROOT/'experiments/r21_signal_confirmation_gpu_v3'
now = datetime.now(timezone.utc).isoformat()
def read(p): return json.loads(p.read_text(encoding='utf-8'))
def save(p, v): p.write_text(json.dumps(v, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
failure = read(V3/'output/pipeline_failure.json')
replay = read(V3/'output/recovery_replay_audit.json')
assert replay['status']=='PASS_EXACT_REPLAY' and replay['changed_rankings']==0
state=read(V3/'launch_state.json')
state.update(status='ERROR_AUDITED', remote_status='KernelWorkerStatus.ERROR',
             last_checked_utc=now, stage='02_public_baseline/frozen_cell_50',
             elapsed_seconds=failure['elapsed_seconds'],
             cause='Second unconditional Engine2 coverage assertion in E004 postflight; same documented 1/480 abstention.',
             exact_replay_queries=480, changed_partial_rankings=0,
             r21_scientific_metrics_computed=False, r22_status='NOT_STARTED_UPSTREAM_FAILURE')
save(V3/'launch_state.json',state)
r22=ROOT/'experiments/r22_selective_reranker_v2/launch_state.json'
state=read(r22)
state.update(status='NOT_STARTED_UPSTREAM_FAILURE', last_checked_utc=now,
             training_started=False, r21_stage='ERROR/frozen_cell_50',
             r21_failure='Second Engine2 coverage assertion; no R21 scientific evaluation reached.')
save(r22,state)
(V3/'RESULTS.txt').write_text('''R21 P2, Kaggle v3: ERROR confirmado el 2 de noviembre de 2026.

Duración: 2454,719 s (40 min 55 s). No se calcularon métricas de confirmación de R21 y R22 NO entrenó con datos reales.

La reparación de v3 recuperó correctamente los cinco canales y reprodujo exactamente los rankings parciales de las 480 consultas (cero cambios). Luego falló otra comprobación de cobertura en la celda congelada 50, dentro de _e004_postflight: exigía Engine2 para las 480 consultas. La ausencia legítima de una lista ya estaba documentada: cero candidatos en los cuatro catálogos dentro de ±30 ppm. La revisión anterior omitió esta segunda comprobación y los accesos directos posteriores a eng[mid]. Es un error de nuestra adaptación, no un resultado científico negativo ni un fallo genérico de Kaggle.

Se recuperaron los artefactos y el estado completo de Engine1, además de las cachés ya verificadas. Esto permite reparar y continuar sin repetir sus inferencias. La evaluación conservará las 480 consultas y contará la abstención; no se cambian respuestas, divisiones, pesos ni criterios. Una nueva ejecución requiere probar también el postflight real y su exportación con 479 listas, no solo el guard anterior.

Evidencias: output/pipeline_failure.json, output/recovery_replay_audit.json, output/recovery_base_engine1.json, remote_final_v3_plain.log. La revisión externa, su reproducción y las erratas están en research/review_20261102/.
''',encoding='utf-8')
status=ROOT/'experiments/STATUS.txt'
with status.open('a',encoding='utf-8') as f:
    f.write('\n\n'+now+' R21 P2 v3 ERROR AUDITED: 2454.719s; exact replay of all480 partial rankings PASS, zero changes. Failed at second Engine2 coverage assertion in frozen cell50; same legitimate1/480 abstention. Our v3 repair missed this postflight and direct eng[mid] exports. No R21 confirmation metrics or real R22 training. Recovered full Engine1 checkpoint and all previous channel caches. No new GPU run or submission yet. External Claude review archived and reproduced exactly in research/review_20261102; original rank functions independently checked. R21 reservoir reconstruction PASS: formula+scaffold-new78, not319; all480 selections and flags reproduce, no prior identity overlap. Proposed Sanpier-heldout NP panel has at most18 identities, below required50: do not launch proposed large run. Strategy R10-confirmation claim and historical LB scores corrected.\n')
print(json.dumps({'recorded_utc':now,'r21':'ERROR_AUDITED','r22':'NOT_STARTED_UPSTREAM_FAILURE'}))
