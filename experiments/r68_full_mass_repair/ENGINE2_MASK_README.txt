R68 — máscara de recuperación del Engine2 completo
2026-11-05. Implementación lista y3contratos CPU pasan. No GPU/panel/respuestas.

Interfaz del adaptador del notebook
    from engine2_mask import patch_engine_cell
    code32 = patch_engine_cell(code32,
        payload_env='R68_PAYLOAD',
        audit_path='/kaggle/working/r68_engine2_mask.json')
    # El runner configura R68_PAYLOAD con el directorio del payload congelado.
    exec(compile(code32, 'masked_frozen_cell32', 'exec'), scope)

El módulo requiere estar en PYTHONPATH también en el subprocess del Engine2,
junto a component_mask.py, legacy_mask.py y metric_key.py ya auditados en R67B.
No carga respuestas ni una correspondencia consulta→identidad. RetrievalMask usa
solo la máscara agregada y tabla global de identidades públicas del mismo payload.

Hook exacto
Fuente extraída estáticamente del ENG_FILES literal de frozen/cell_32.py a
source_engine2/casmi_engine.py. main(:488-491) construye POOL, asigna L['row_p'],
borra identidades deL y llama build_index. Se inserta antes del borrado:
    from engine2_mask import install_engine2_mask
    L, guard = install_engine2_mask(globals(), L, POOL,
        payload=os.environ['R68_PAYLOAD'], audit_path=...)

El adaptador valida AST de las cinco funciones que envuelve, su hook único y el
launch original; convierte workers=os.cpu_count() a workers=1. OMP/BLAS/Numba/Torch
siguen requiriendo el sitecustomize/envCPU1 del lanzador. No cambia rankers, modelos,
features, fusión, tolerancias o química. Las modificaciones alteran únicamente la
recuperación permitida y agregan comprobaciones. Entrenar HGB con las filas públicas
durante reproducción sigue siendo comportamiento original del Engine2, no nuevo
entrenamiento experimental de este módulo.

Rutas y máscara
build_pool(:145-188) reúneCOCONUT+ChEBI/LIPIDMAPS+PubChemLite+estructurastrain,
ordena por masa y construye una única tabla de fingerprints/masas/claves/SMILES.
El hook ocurre DESPUÉS de esa unión; por tanto no basta excluir solo train y aquí
se filtra cada ventana de TODO el catálogo combinado. Arrays y pids no se recortan
ni se reindexan: se conservan alineación de fingerprints y referencias L.row_p.

Referencias espectrales: cierre R67B porSMILES/rawkey/métrica/grupo; compact_arrays
del legacy auditado conserva orden y picos. Copia metadatos por keep y compacta los
arrays de picos en sitio, que son asignaciones privadas del proceso, no archivos
montados. Verifica cierre de todos los grupos y links restantes al pool permitidos.
El array de identidad del catálogo permanece físicamente en memoria; no se usa como
canal de recuperación fuera de ventanas filtradas en esta versión fijada de código.

pool_window10/30ppm: devuelve subconjunto de índices originales con orden preservado.
build_index: audita lib_rows y representantes all/pos/neg después de crear índices.
molecule_channels: audita estructuras de coincidencia directa, ana y anapol.
compute_channels: audita cada rec.cand y sus padres análogos antes de fragmentos/ranking.
make_submissions: comprueba que ningún output/filler recuperado sea identidad oculta.
El eng_runner externo toma top40 desde esos mismos rec.cand, no abre otro catálogo.

Auditoría de otros canales ocultos
pool_fps y bloques de masa/fragmentos acceden por r.cand ya validado. Propagación de
análogos accede por los pids de ana/anapol ya validados. pv_fp predice vectores desde
espectros; no abre una biblioteca o catálogo de candidatos. rank_train.npz y
sim_rank_rows_nofp.npz entrenan los rankers originales; la máscara no desentrena ni
reclama ausencia de exposición de pesos. POOL.k2i se usa para asignar L.row_p ANTES
del hook y no vuelve a consultarse en la ruta fijada. No se halló otro mecanismo de
recuperación de estructuras dentro del Engine2 inspeccionado.

Recibo /kaggle/working/r68_engine2_mask.json
scope: ENGINE2_LIBRARY_POOL_AND_ANALOGS
status: INSTALLED_NOT_YET_FULLY_AUDITED al instalar;
        PASS_ENGINE2_RETRIEVAL_MASK solo al completar outputs comprobados.
Campos: mask_sha256,lookup_sha256,source_function_pins,pool_rows,
pool_reindexed=False,pool_arrays_modified=False,library,
windows,index_checks,channel_checks,record_checks,submission_checks.
Cada record_check tiene query_id opaco,candidates,remaining_forbidden=0.
La ventana registra masa observada,ppm,before/removed/after; ninguna respuesta.

Fail-closed
La celda pública atrapa fallos del subprocess y continuaría con ENG vacío. El
adaptador exige ENG no vacío, reciboPASS y coincidencia entre entradasENG y registros
con candidatos. Un registro legítimo sin candidatos no se confunde con un error.
audit_path debe estar ausente antes de lanzar, para no aceptar un recibo viejo.
Si se ejecuta el canal dos veces en un kernel, usar rutas únicas o procesos frescos.
No reintentar automáticamente. restore_functions restaura solo wrappers para tests;
la biblioteca compactada no se puede deshacer y requiere reconstrucción si se desea
otro régimen. En ambos brazos científicos usar la misma máscara y caches frescos.

Contratos CPU
    .venv\Scripts\python.exe -I experiments\r68_full_mass_repair\test_engine2_mask.py
3tests: picos/CSR exactos, ventana10vacía yfallback30permitido, pids/huellas alineados,
índices/análogos/candidatos/output limpios, restauración de funciones, rechazo de
fuentes/hook cambiados e inserción exacta del adaptador. Ejecutan funciones originales
AST; solo se sustituyen inferenciaFP ymultiprocessing serial para la prueba sintética.
Resultados: checks/ENGINE2_MASK_TEST_RESULTS.json. No es evidencia predictiva.
