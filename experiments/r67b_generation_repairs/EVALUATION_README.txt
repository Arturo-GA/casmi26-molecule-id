Evaluador preparado, NO ejecutado

evaluate.py consume exactamente el contrato component_runner/component_mask:
r67b_complete.json, r67b_predictions.jsonl, r67b_runtime_audit.json,
r67b_parity.json y r67b_executed_sources.json. El root debe congelar los archivos
y avisar explícitamente al custodio antes de cualquier lectura de predicciones.

Ejemplo de invocación POSTERIOR, con hash realmente registrado:
.venv/Scripts/python.exe -I experiments/r67b_generation_repairs/evaluate.py
  --run-dir experiments/r67b_generation_repairs/output
  --freeze-sha256 HASH_DEL_R67B_COMPLETE_JSON
  --out experiments/r67b_generation_repairs/evaluation
  --ack-after-root-freeze-notice

No ejecutar el ejemplo ahora. El directorio --out debe ser nuevo; el evaluador
rechaza sobrescribir resultados. La bandera reconoce aviso previo del root,
no proporciona aislamiento criptográfico de archivos compartidos.

Antes de abrir respuestas verifica hashes,60filas20x3,2paridades exactas del
observer,recibos de referencias/ventanas/semillas, estructuras recuperadas libres
de máscara, padres admitidos y combos trazados de cada propuesta generada.
La igualdad entre brazos compara conjuntos recuperados, no scores de ranking.
El Top25 se conserva tal cual Engine1, prefijo exacto del Top60: no inserta una
deduplicación canónica distinta de la implementación. Cuenta aliases duplicados.

Runtime requerido: status=PASS_ENGINE1_ONLY,scope=ENGINE1_ONLY,mask_sha256,
lookup_sha256,query_mapping_loaded=false,all_full_baseline_channels_run=false.
main_library/external_library:statusPASS,rows_before,rows_after,removed,
remaining_forbidden0. main_pool:statusPASS,windows[],candidate_checks[] yremaining0.
analog_seeds:statusPASS,checks[] yremaining0. Espera60checks de brazos y2paridades
adicionales en checks. main_pool certifica ventanas consultadas, NO filtrado
global de710k. Sus recibos son atestacionesruntime; no una segunda lectura de
todos los espectros de referencia. Los candidatos/semillas exportados sí se
revisan independientemente usando normalización métrica y rawaliases.

Si no se invoca generación, el runner exporta generation_audit objeto con
mode/query_id,audit_completetrue,skippedtrue,skip_reason explícito,parents[],
products[],observer_errors[] ygeneration_exceptionnull; no null silencioso.

Primaria: cobertura del objetivo en propuestas generadas aceptadas de12retiradas.
Secundarias: cobertura al retornar productos antes de filtros de aceptación,
cobertura de trazas aceptadas,Top25,Top1,MRR25 de Engine1 y daño en8controles.
Cobertura pre-filtros NO incluye intermediarios descartados antes de truncación
del derive: se limita al conjunto observado por el generador. Las tasas12/8
son descriptivas. No optimización ni resultado de la base completa0.480.

LABEL_JOIN_GATE.json se escribe antes de abrir respuestas. Después produce
RESULTS.json agregado y per_query_private.json sin divulgar SMILES o claves;
este último revela los grupos/cambios de cada consulta y debe tratarse como
privado hasta que termine toda revisión congelada.

Validación realizada al preparar: compilación estática del script. NO se ejecutó
el evaluador, NO se leyeron outputs/answers y NO se entrenó o lanzó GPU.
