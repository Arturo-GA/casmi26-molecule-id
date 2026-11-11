R67-B NP20: panel preparado; ejecución de motores aún NO auditada

Archivos que puede leer el analista

queries.parquet y sample.csv:20consultas/75espectros, IDs opacos nuevos.
PROTOCOL.txt: selección preinscrita antes de elegir identidades.
safe_manifest.json: hashes, procedencia y agregados; no respuestas por caso.
PREPARATION_AUDIT.json: PASS_PREPARATION_ONLY.

No abrir curator_private/answers_DO_NOT_OPEN_BEFORE_FREEZE.json ni prepare_panel.py
durante análisis. La primera contiene verdad, grupos12/8 y correspondencias.
La máscara agregada contiene identidades prohibidas pero no las relaciona con
consultas. El analista puede inspeccionar esquema y agregados, NO sus valores.

Resultado de la preparación

99identidades elegibles entre86grupos de esqueleto;20seleccionadas por hash fijo,
una por grupo. Segundo hash fija12retiradas y8controles; orden/pseudónimos opacos.
Todas son NP timsTOF, [M+H]+ positivo, con al menos3 energías positivas distintas
en registros de CE única y>=5picos limpios por registro. No hay selección por
átomos raros, resultados previos, dificultad de generación o respuesta en lista.
Reproducción exacta de75observaciones fuente; no duplicados espectrales idénticos
eliminados en estas20. La preparación ejecutable tardó12.8s CPU1, además del
trabajo de implementación/auditoría. No GPU, entrenamiento, envío o reserva.

Exposición:20/20identidades en train yMSG;3en antigua validaciónSanpier, que el
refitfinal incorporó. NP250 fue desarrollo del congelado y parte del aprendizaje
del rankerEngine2. Incluso con retirada correcta, los pesos pueden recordar.
Este diseño mide un mecanismo bajo ausencia inducida de recuperación, NOC3real.

Payload permitido para el empaquetador, mediante whitelist exacta

1. queries.parquet
2. sample.csv
3. PROTOCOL.txt
4. safe_manifest.json
5. curator_private/mask_payload/reference_mask.json
6. curator_private/mask_payload/reference_identity_lookup.parquet

No copiar curator_private recursivamente. Nunca adjuntar answers, scripts del
custodio, PRESELECTION_RECEIPT o futuros archivos de evaluación al notebook.
La tabla global de lookup es pública y tiene277566filas; no es una lista de
consultas. La máscara tiene12claves métricas,12clavesraw,12tokens de grupo y17
hashes de representaciones explícitas; afecta16filas de referencia conocidas.
Los8controles no intersectan su cierre de identidad. No se reutilizó máscaraR61.

Esquema de reference_mask.json (valores no mostrar al analista)

protocol: R67B_GENERATION_RECOVERY_MASK_V1
query_count:20
withdrawn_count:12
control_count:8
group_count:12
forbidden_metric_keys:list[str]
forbidden_raw_keys:list[str]
blocked_group_tokens:list[str]             # SHA256(str(identity_group))
forbidden_smiles_sha256:list[str]
scope: RECOVERY_REFERENCES_POOLS_SEEDS_CACHES_ONLY
allow_legitimate_generated_targets:true
query_to_identity_mapping_included:false
near_isomer_similarity_is_not_identity_exclusion:true

reference_identity_lookup.parquet:
normalized_smiles:string, group_token:string, metric_key:string.
La clave de métrica usa RDKit2026.03.3, elimina estereo, canonicaliza tautómero y
toma InChIKey14. No desala ni neutraliza. Si otro canal usa versión/normalización
distinta, verificar alias antes de aceptar su clave como equivalente. Comparar
solo InChIKeyraw no cumple el contrato. Tampoco eliminar isómeros porque se
parecen: un library_max>=0.87 no prueba identidad ni obliga a descartarlos.

Contrato pendiente por canal para la instrumentación

A. Referencias espectrales main + extensión externa: aplicar cierre global a
estructuras/IDs antes de construir índices o buscar espectros. Filtrar metadatos,
offsets y arrays de picos de forma coherente. La extensión con referencias
adicionales debe auditarse separadamente. Un caché creado antes de la máscara
debe regenerarse o probar que no conserva identidad prohibida.

B. Engine2: filtrar biblioteca y su pool de estructuras, no solo biblioteca.
Mantener alineados SMILES/rawkeys/huellas/masas y cualquier índice de candidatos.
Los rankers precalculados ya están expuestos; filtrar inferencia no desentrena.
No afirmar que el ranker es held-out por retirar referencias.

C. Engine1/main pool: train∪COCONUT∪ChEBI/LMSD/PubChemLite y cualquier caché de
masas/huellas deben excluir identidades prohibidas antes de recuperación y antes
de construir semillas de edición. Si el generador oculto lee otro pool interno,
ese acceso también requiere exclusión verificable; de lo contrario no se puede
certificar la ruta como generación bajo retirada.

D. PubChem: excluir la unión de claves métricas/raw compatibles de TODA ventana
de masa recuperada, de shortlist y de outsiders/fill posteriores. Una clave del
índice público no se asume válida sin el contrato de normalización. Antes de
entregar semillas/propuestas recuperadas, hacer comprobación canónica explícita
de sus SMILES. Registrar filas rechazadas sin exponer qué consulta es retirada.

E. DreaMS y otros rellenos: cualquier candidato estructural rescatado por masa,
vecino o caché sigue siendo recuperación. Debe pasar el mismo filtro aunque solo
llene posiciones vacías. Revisar también cachés de submissions/pre-fusión.

F. Simuladores y scorers: aceptan estructuras recuperadas admitidas o estructuras
recién generadas con procedencia. Sus pesos mantienen exposición documentada.
No bloquear una estructura legítimamente generada porque coincide con la máscara.
El filtro es de fuentes/semillas de recuperación, no un veto universal de salida.

G. Generación: registrar semilla admitida, operador/ediciones, configuración,
presupuesto, validez química, estructura resultante y puntuación. Un hallazgo
en la web o en un pool alternativo es recuperación externa, no generación.
Nunca proporcionar fórmula verdadera ni escoger semilla por distancia a verdad.
Las claves de máscara NO son features, objetivos ni datos para reconstrucción.

Auditorías requeridas antes de declarar que el runtime pasó

- Fijar hashes de consulta, sample, máscara, lookup, código y pesos antes delrun.
- Por canal: filas/identidades antes, retiradas y después; comprobar cero
  coincidencias prohibidas entre referencias, recuperados y semillas.
- Probar el filtro con fixtures sintéticos/técnicos ajenos a las20consultas,
  incluyendo serialización/tautómero y alias de rawkey. Ninguna respuesta del20
  debe usarse como seed ni ejemplo de entrenamiento.
- Marcar propuestas recuperadas y generadas separadamente. La lista generada
  puede contener identidad prohibida; exigir ruta verificable en ese caso.
- Confirmar que ninguna tabla de respuestas ni mappingconsulta->clave fue leída.
- Congelar las20listas top25, evidencia y trazas antes de permitir evaluación.
- No tratar recall0 de un brazo exclusivamente recuperador con verdad retirada
  como prueba de superioridad competitiva: es una consecuencia del diseño.

La preparación actual solo verifica máscara/tablas y controles; no ha ejecutado
estos canales. Si alguna exclusión no se puede instrumentar, parar o declarar
un alcance más limitado antes de GPU. No etiquetar PASS_COMPLETO por haber
generado reference_mask.json.

Coste restante: revisión de contratos y smoke primero. La viabilidad previa
estimó45–90min de preparación integral incluyendo instrumentación; este payload
solo resuelve selección/identidad. Perfilar generación en2fixtures ajenos al20
antes de anunciar duración de GPU. El historial de la base sugiere30–60min para
20consultas sin una generación nueva costosa, pero ese coste NO está medido para
R67-B y no constituye lanzamiento. CPU1, preservar>=20GiB, sin recordatorios.
