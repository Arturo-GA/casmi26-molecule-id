BASE PÚBLICA CONGELADA Y PLAN DE SEÑALES — 16 NOVIEMBRE 2026

Alcance autorizado: GitHub + notebook privado Kaggle; ejecutar solamente la base y sus etapas originales. No implementar ni entrenar las diez investigaciones, ni enviar submission a la competición.

Selección
Se elige mathleteutd/casmi26-0-492-test-set-network-rerank, versión API7, como base pública con resultado histórico reportado0.492 y linaje inspeccionable. No afirmamos que sea el mayor score numérico reproducible de toda Kaggle ni que una nueva ejecución reproduzca ese0.492. La API Code ordena por score pero no expone el score numérico ni vincula el mejor histórico a la fuente actual.

El primero en scoreDescending es heliosli/casmi26-0-495. Sus pesos actuales rr-v3,frigid-e1,joint-ranker,m5-v2d,pxv2-deploy,rt-np son demos inicializados; analyticon-megx es un catálogo sintético. Los metadatos lo declaran expresamente. Tres consultas a versiones1 originales devolvieron404 y la API sólo enumeró versión2demo; no se recuperaron pins originales del notebook. No se supone inexistencia absoluta, pero no hay una reproducción accesible verificada. Por eso no se ejecuta ni se presenta su demo como base0.495.

Otros candidatos superiores en el orden público: flexonafft actualmente descarga un entrenador de isómeros sin submission; heetp0 y zz3t3rn41 incluyen cambios de bibliotecas, catálogo y/o red cuyo resultado actual no está verificado. Sus encabezados0.525+/0.500 no son evidencia de puntuación. Los snapshots de inspección permanecen localmente en research/review_20261116/public_best_candidates/.

Qué se prepara
- selected_source/: notebook y metadata exactos, atribuidos a mathleteutd y autores citados dentro de su sección Credits.
- build.py: empaquetado reproducible y auditoría estática. No ejecuta inferencia ni entrenamiento.
- ready/: notebook derivado privado de jarturo y metadata para Kaggle. Mantiene reglas, pesos de fusión y red del original; sólo adapta ejecución visible completa y añade comprobaciones/recibos.
- BUILD_AUDIT.json: hashes, adaptación exacta y verificaciones de código.
- evidence/: metadatos públicos del descarte0.495 y snapshot de clasificación, sin credenciales.
- ../../docs/DIEZ_RUTAS_SENAL_20261116.txt: los diez protocolos y rutas de continuación. Son sólo diseño.
- RUN_STATUS.json: estado observado del lanzamiento autorizado, cuando se cree.

Por qué hace falta adaptar el modo de ejecución
El notebook original usa COMMIT_MODE='fast': en el commit visible escribe candidatos ficticios; el pipeline congelado también limita su smoke a12 consultas. Un estado COMPLETE así no verifica inferencia. La copia utiliza un flag propio explícito para procesar todas las moléculas visibles y registra la adaptación. No falsifica la variable reservada KAGGLE_IS_COMPETITION_RERUN. Conserva los módulos y frozen originales con hashes, y audita las modificaciones técnicas.

Qué puede demostrar esta ejecución
La ejecución sobre las400 moléculas visibles verifica que las etapas reales corren y el archivo definitivo tiene estructura válida. El visible contiene ejemplos del entrenamiento: no es validación de señal, no estima MRR oculto y no permite declarar mejora. Ninguno de los diez experimentos se integra en esta base.

Reproducción y atribución
La copia preserva créditos y licencias de los autores y sus adjuntos. Los datasets externos no se redistribuyen en Git; se adjuntan desde sus fuentes públicas en Kaggle. Los hashes del código y del entorno derivado no sustituyen auditoría de procedencia de todos los pesos y caches entrenados. El linaje rank_train.npz/sim_rank_rows_nofp.npz sigue pendiente de reconstrucción completa según el informe previo: esta ejecución técnica no resuelve ese punto ni constituye envío oficial.

Destino
GitHub privado: Arturo-GA/casmi26-molecule-id, rama codex/public-base-signal-roadmap-20261116.
Kaggle privado creado (versión1, id145490958): https://www.kaggle.com/code/jarturo/casmi26-public-0-492-base-full-visible-audit
Kaggle eligió el slug a partir del título en el primer push. evidence/launch_metadata.json conserva la solicitud; el constructor ahora utiliza el identificador real para futuras actualizaciones. No se hizo un segundo push para este ajuste de metadata.
Fuente: https://www.kaggle.com/code/mathleteutd/casmi26-0-492-test-set-network-rerank
Plan: docs/DIEZ_RUTAS_SENAL_20261116.txt
Cronograma solicitado después de la revisión: docs/CRONOGRAMA_MODELO_GENERATIVO_20261116.txt (17nov–14dic, sólo planificación; no inicia experimentos).
Ampliación de GPU rentada/presupuesto yPC: docs/AMPLIACION_RECURSOS_GPU_20261116.txt.
Revisión anterior: research/review_20261116/INFORME.txt

Los cambios locales preexistentes de docs/HISTORIAL_EXPERIMENTOS.md, docs/TRASPASO_20261111.md y experiments/STATUS.txt no pertenecen al empaquetado y se conservan sin añadirlos a este commit.
