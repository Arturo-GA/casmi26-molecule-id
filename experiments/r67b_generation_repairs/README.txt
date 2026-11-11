R67B — REPARACIONES AISLADAS DEL GENERADOR REAL DE LA BASE 0.480
Fecha: 2026-11-05

Estado: implementación y contratos CPU listos. No se ha medido mejora predictiva,
MRR, top25 o leaderboard. Estos fixtures tienen respuestas conocidas por diseño y
NO son un panel científico. La base, los pesos y los archivos públicos no se editan.

Archivos
generation_patch.py: parche reversible sobre el Engine ya envuelto por V1FE.
test_generation_patch.py: contratos CPU de paridad, aislamiento y límites.
checks/TEST_RESULTS.json: resultado reproducible y detalle de controles.
checks/BASELINE_EXAMPLE_AUDIT.json: ejemplo completo de la traza de una molécula
  sintética conocida; no procede de reservas ni del panel de evaluación.
MASKING_REVIEW.txt: condiciones de ocultación de pool/biblioteca para integrar.

Tres brazos, sin combinación de reparaciones
1. baseline_observer
   Invoca E.generate ORIGINAL y hooks_v1.derive_rec ORIGINAL. No copia ni reescribe
   sus features. Observa sus marcos Python mediante sys.settrace y contadores.
2. mass_delta_only
   Conserva SMARTS, orden, límites y todos los demás deltas. Ajusta únicamente el
   delta declarado de carboxyl_CH3: O2 se convierte en O2-H2. Una combinación que
   contiene la regla dos veces recibe dos ajustes. No agrega direcciones inversas.
3. reverse_order_only
   Conserva íntegro el prefijo de combinaciones original. Agrega al final los
   inversos de pares de reglas diferentes, en el mismo orden de la tabla original.
   No modifica ninguna masa declarada, incluyendo el defecto carboxyl_CH3.

Los dos modos modificados ejecutan los MISMOS objetos de código de generate_rec y
derive_rec, clonados con namespaces privados. Únicamente cambia el objeto derive
que responde matching_transforms; apply_transform usa los SMARTS originales. No
se editan _TRANSFORMS, _COMBOS ni hooks_v1.derive_rec globales. El registro _COMBO
sigue siendo el registro original de la consulta para que V1FE reciba los combos.
La instalación temporal cambia solo E.generate; al salir del contexto se restaura.

No cambia gen_steps: el legado guarda1 incluso para dos pasos. Se conserva porque
los pesos fueron entrenados con esa semántica; la longitud verdadera está en combo.
No se alteran priors, familias V4, fingerprints, fragmentos, LightGBM, scores ni
pesos de fusión. Las familias deben calcular normalmente sus features después de
la generación y pueden producir features distintas para productos nuevos.

Presupuestos
Se exige cfg.gen_max_per_parent=60 y cfg.gen_max_total=150, tanto al crear el parche
como al invocarlo. Se conservan800 aplicaciones de reacción por padre, 24 intermedios
por etapa y límites32/16 de productos por aplicación porque el código es idéntico.
La tabla original tiene1127 combinaciones(46 simples+1081 pares), el brazo inverso
tiene2162(1035 direcciones adicionales). Estas solo se intentan si queda presupuesto.
Límite60 se aplica a SMILES brutos ANTES de normalización/deduplicación métrica/masa.

En reverse_order_only, los productos del algoritmo original por padre son el prefijo
de la enumeración ampliada, pero NO se garantiza un superset global de candidatos:
productos adicionales de padres tempranos pueden gastar el límite150 y desplazar
productos de padres tardíos. El runner debe medir añadidos Y desplazados por clave
canónica, además del total. No aumentar los límites para el experimento comparativo.

Integración en el runner (después de V=V1FE(...))
    import hooks_v1
    from generation_patch import GenerationPatch

    with GenerationPatch(E, hooks_v1, mode='baseline_observer') as patch:
        for q in queries:
            patch.query_id = str(q.opaque_id)
            # Enmascarado del pool/biblioteca lo prepara el runner, no este parche.
            C, X, F, names, info = V.run(q.spectra, q.target_mass, exclude=q.lib_mask)
            if patch.last_audit is not None:
                patch.write_last_audit(q.audit_path)
            else:
                # E.run omite E.generate si no hay analogs: registrar esta condición.
                record_no_generation(q.opaque_id)
            # Evaluar y guardar ranking fuera de este parche con el ranker intacto.

Asignar patch.query_id ANTES de cada V.run limpia la auditoría anterior, incluso si
se reutiliza el identificador. Una consulta sin generación deja last_audit=None.
No usar write_last_audit sin una llamada terminada; falla para impedir trazas falsas.
No llamar hooks_v1.install de nuevo dentro del contexto. No usar varios threads o
engines en paralelo en el mismo proceso. Un depurador/tracer activo causa rechazo
explícito, en vez de interferir silenciosamente. No se establece paralelismo interno.

Fuentes aceptadas
El parche verifica SHA256 de los archivos originales de hooks_v1.py y derive.py,
coincidentes con la dependencia pública y MANIFEST de R67. Deben existir como archivos
en la ejecución (la dependencia Kaggle normal cumple esta condición). No admite una
implementación distinta que casualmente use los mismos nombres. Código/fuentes de
R67 en research/r67_class3_generation_audit/public_source, con hashes completos en
research/r67_class3_generation_audit/STATIC_SOURCE_PINS.json.

Auditoría producida
Por consulta: modo, query_id, masa objetivo, número de claves excluidas, fuentes,
duración(incluye observación), presupuesto, conteos y estado audit_complete.
Por padre: SID/rango/similitud, SMILES, delta/tolerancia, combos iniciados y origen,
aplicaciones usadas, presupuesto restante, productos antes/después del corte60,
conteos de productos de reacción inválidos/duplicados y si se alcanzaron límites.
Por producto: padre, SMILES bruto, combo, origen(original, masa corregida o inverso),
clave/SMILES normalizados cuando están disponibles, resultado de filtro y posición
de aceptación. Rechazos: normalización, clave, alias del pool/generado, propiedades,
masa y fingerprint. Excepciones de derive tragadas por el original se registran.
No se serializan fingerprints ni espectros ni respuestas dentro de la auditoría.

Límites de los contadores
Alcanzar32/16 productos no prueba truncamiento: puede haber exactamente ese número.
Alcanzar60/150 es un indicador de saturación, no prueba que quedara un producto útil.
Una excepción interna de observación NO altera el resultado original: audit_complete
seráFalse y observer_errors tendrá detalle. El gate debe rechazar esa traza; no
presentarla como observación completa. Las excepciones reales del generador conservan
su comportamiento y se propagan; sys.settrace se restaura siempre.
Estos contadores solo cubren generación. El runner debe guardar candidatos completos,
rangos y hashes antes/después del ranker y de cada fusión que decida ejecutar.

Reproducción local CPU1, sin GPU ni red
    .venv\Scripts\python.exe -I experiments\r67b_generation_repairs\test_generation_patch.py
El script fija hilosBLAS/Numba a1, ocultaCUDA y desactiva JIT de Numba. No cambia .venv.

Validación realizada
7 tests pasan; tiempo de los tests1.69s en esta máquina(RDKit2026.03.3).
-13 fixtures conocidos: igualdad exacta de candidatos, orden, campos escalares,
 hashes byte a byte de fingerprints/fragmentos, y _derlog, con química real.
-Tolueno→ácido benzoico: solo mass_delta_only recupera el producto conocido.
-Acetato de fenilo→anisol: solo reverse_order_only recupera el producto conocido.
-Rechazos por duplicados del pool/generados registrados y paridad conservada.
-Restauración ante excepciones, tablas/cache global sin cambios, auditoríaJSON válida.
-Prefijo de combos originales y aislamiento de masas verificados exhaustivamente.
-Fronteras800/60/150 disparadas ejecutando el código original con ayudantes sintéticos
 explícitos SOLO en ese test de límites. No se interpreta ese test como química real.

Próximo gate (a cargo del runner/protocolo)
Primero comparar estos tres brazos en un panel fijo con máscaras y rutas de padres
auditadas, antes de ICE/GL o entrenamientos. Medir nuevas propuestas válidas, pérdidas,
saturación y ranking Engine1. Cualquier conclusión sobre mejorar0.480 necesita la
evaluación completa posterior; arreglar dos fixtures no demuestra incremento de0.020.
