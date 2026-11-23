# Prompts para Codex — 23 de noviembre de 2026

Tres encargos independientes entre sí y de lo que hace Claude en paralelo. Se pueden pasar tal cual.
Orden de prioridad: 1, 2, 3.

Reglas comunes (van repetidas dentro de cada prompt para que cada uno se pueda pegar solo):
Codex escribe solo en sus carpetas nuevas; no toca `experiments/exactmass_prod_20261121/`,
`experiments/eprior_20261122/` ni `submissions/hr_exactmass_0495/`; no envía a la competencia; no abre las reservas
selladas; escribe `PROTOCOL.txt` antes de ejecutar; pregunta a Arturo antes de gastar GPU de Kaggle o dinero de RunPod.

---

## Prompt 1 — Banco externo de productos naturales con las listas reales de la base 0.501

```text
Contexto. Competencia Kaggle Enveda CASMI 2026 (repo C:\Kaggle\CASMI 2026, leer CLAUDE.md y experiments/STATUS.txt,
entradas del 22 y 23 de noviembre). La mejor base pública es kozykappa/casmi26-0501-0502-e180x-npx (0.501); está en
research/review_20261120/public/kozykappa_casmi26-0501-0502-e180x-npx/. Claude encontró una regla nueva a nivel de
líder basada en documentación de PubChem (experiments/exactmass_prod_20261121/RESULTS.txt, secciones 16 y 18). El
problema es que no hay ningún banco local con (a) listas reales de la tubería pública y (b) productos naturales que
la tubería no haya visto. El único banco con listas reales es R10 (experiments/r10_r8_confirmation_0479_gpu/): 512
identidades externas de GNPS, casi todas no naturales, corridas sobre una base antigua (0.479).

Objetivo. Construir "R10b": un banco de identidades EXTERNAS a train.parquet, con prioridad a productos naturales,
puntuado con la base 0.501 sin cambios, y exportar por consulta las 25 candidatas finales con su evidencia.

Qué hacer.
1. Censo (CPU, sin Kaggle). Reutiliza la maquinaria de R10 (fetch_external.py, prepare_panel.py, metric_key.py).
   Fuentes: los registros GNPS de Zenodo 20042904 que ya usó R10 y cualquier otra biblioteca pública de MS/MS con
   licencia abierta que no esté ya en train.parquet (revisa MoNA, MS-DIAL públicas, BMDMS-NP, RIKEN PlaSMA; anota
   licencia y URL de cada una). Excluye toda identidad métrica presente en train.parquet y las 512 de R10 no se
   repiten como nuevas. Clasifica cada identidad candidata con las tablas públicas que ya están en
   research/external/pubchem_popularity_prior/ (pool_popularity.csv, pc_ik14.npy, pc_lsid.npy, pc_lpmid.npy,
   pc_src_mask.npy): producto natural (np_coconut o np_lotus), documentación pop = log1p(sustancias)+log1p(pubmed),
   y marca de "biblioteca espectral" (bit 0 de src_mask). Entrega el recuento por fuente y por estrato antes de seguir.
2. Panel. Selección por hash fijo antes de predecir, separando calibración y confirmación por esqueleto. Meta: al
   menos 300 productos naturales externos; si no hay tantos, di cuántos hay y completa con no naturales hasta 800
   consultas. Etiquetas en archivo aparte que la inferencia no lee. Los mismos filtros de soporte de R10.
3. Corrida. Adapta la base 0.501 igual que public_adapter.py adaptó la 0.479: solo rutas de consultas y de
   sample_submission, sin tocar ranking, modelos, priors ni presupuestos. Exporta, además de submission.csv, todos
   los CSV intermedios submission_pre_*.csv, neural_candidate_features.parquet (molecule_id, smiles, metric_key,
   baseline_rank, neural_score, library_max, main_rank, pubchem_rank), merge_report.json y los audit de UNIQ, NPX,
   E180X y APRIOR. Las 512 de R10 se vuelven a correr en la misma tanda para tener continuidad con la base nueva.
   Kaggle T4 tarda unas 5 h 20 min por 400 moléculas; parte el panel en tandas de 400 y pide autorización a Arturo
   antes de lanzar cada una (cupo semanal de GPU: quedan ~20 h hasta el 28-nov; tope de 2 sesiones).
4. Evaluación mínima con las etiquetas: MRR@25, primer puesto correcto, respuesta en la lista y respuesta ausente,
   por estrato (producto natural o no, documentación de la respuesta < 3, 3-5, 5-8, >= 8, con y sin marca espectral).

Entregables. Carpeta nueva experiments/r10b_external_np_0501/ con PROTOCOL.txt (antes de ejecutar), SOURCES.txt,
panel y etiquetas, exportaciones y RESULTS.txt. Una línea en docs/HISTORIAL_EXPERIMENTOS.md y entradas en
experiments/STATUS.txt (solo añadir al final, fecha UTC).

Reglas. No enviar nada a la competencia. No abrir reservas selladas (confirmación de R32, fold 0 de R27, R21/R22,
las 199 consultas de V589). No tocar experiments/exactmass_prod_20261121/, experiments/eprior_20261122/ ni
submissions/hr_exactmass_0495/. Nada de NIST en datos nuevos. Todo privado en Kaggle. No hacer push ni PR sin que
Arturo lo pida. Informar los resultados tal cual, con fallos técnicos incluidos.

Qué devolver a Arturo al terminar cada fase: (1) recuento del censo; (2) panel congelado con sus hashes;
(3) estado de cada corrida; (4) tabla de la evaluación mínima y la ruta de las exportaciones para que Claude
evalúe ahí las reglas de líder.
```

---

## Prompt 2 — Revisión independiente del parche de documentación antes de gastar el envío reservado

```text
Contexto. Repo C:\Kaggle\CASMI 2026, rama codex/public-base-signal-roadmap-20261116. Claude añadió a la capa final
pública (función pxm_merge del notebook kozykappa 0.501) una regla que deja a una candidata documentada tomar el
primer puesto. Archivos: submissions/hr_exactmass_0495/dl_block.py, dl_tier_block.py, build.py (opciones --doclead,
--doclead-k, --doclead-tier), test_doclead.py. Evidencia: experiments/exactmass_prod_20261121/RESULTS.txt secciones
16 y 18, scripts p16_panel_pop.py, p17_r10_pop.py, p17b_r10_class2like.py, p21_build.py, p21_eval.py,
p21b_thresholds.py, p21c_rules_r10.py. Hay un envío de sondeo ya hecho (ref 58747983) y un notebook construido sin
lanzar (submissions/hr_exactmass_0495/kernel_c_0501_dl, base 0.501 con filtro NIST + la regla, sin el modelo HR).

Objetivo. Una revisión que NO parta de las conclusiones de Claude: buscar errores y fugas antes de usar un envío.

Qué revisar.
1. Código del parche: lee dl_block.py y dl_tier_block.py dentro del notebook generado
   (submissions/hr_exactmass_0495/kernel_c_0501_dl/*.ipynb, celda que contiene "def pxm_merge("). Busca: casos en que
   la regla pueda actuar sobre un líder de biblioteca; candidatas sin evidencia; claves de 14 caracteres que no
   coincidan entre metric_key y las tablas de PubChem; orden de las capas posteriores (regla de masa, red N-1c,
   overlay externo, cola P5, FR 3-25, APRIOR, UNIQ, NPX, E180X) que deshaga o duplique el cambio; consumo de memoria
   y tiempo de la consulta a pc_ik14.npy (1.5 GB) en la reejecución oculta; qué pasa si falta alguna tabla.
2. Réplica independiente en R10: escribe tu propio script (no importes los de Claude) que aplique la regla sobre
   experiments/r10_r8_confirmation_0479_gpu/output/neural_candidate_features.parquet con las etiquetas de
   upload/labels.json y las tablas de research/external/pubchem_popularity_prior/, y compara con p17b: Claude
   informa +0.019 (IC95 +0.005 a +0.035; 27 aciertos, 11 fallos) en las 457 moléculas cuya respuesta no lleva la
   marca espectral, con el modelo HR en la ranura, y +0.017 (24/12) solo con el kit.
3. Fuga y sesgo de selección: la regla, el peso 0.5 y K=5 se eligieron mirando R10 y el panel. Estima cuánto del
   +0.017 puede ser selección (por ejemplo, validación cruzada anidada sobre la rejilla completa de p17_r10_pop.py)
   y di si el resultado sobrevive.
4. Ejecuta submissions/hr_exactmass_0495/test_doclead.py b0501_v1 kernel_c_0501_dl con
   .venv\Scripts\python.exe -I -X utf8 -B y confirma las 6 pruebas.

Entregables. Carpeta nueva research/codex_review_doclead_20261123/ con REVIEW.md: hallazgos ordenados por gravedad,
cada uno con archivo y línea, un caso concreto que lo dispare y si está confirmado o es plausible; tu réplica con
sus números; y un veredicto: enviar tal cual, enviar con cambios (cuáles) o no enviar.

Reglas. Solo lectura sobre los archivos de Claude; escribe únicamente en tu carpeta nueva. Sin Kaggle, sin envíos,
sin push. No abrir reservas selladas.
```

---

## Prompt 3 — Tubería pública 0.501 fuera de Kaggle (RunPod) para bancos grandes

```text
Contexto. Repo C:\Kaggle\CASMI 2026. La reejecución de la base pública 0.501 en Kaggle tarda ~5 h 20 min por 400
moléculas y la cuenta tiene 30 h de GPU por semana y 2 sesiones a la vez. Para validar reglas de líder hacen falta
bancos de más de mil moléculas con las listas reales (ver Prompt 1). Arturo tiene saldo en RunPod (15 USD) y pide
usarlo con eficiencia. El acceso ya existe en esta PC (credencial cifrada que tú configuraste). Claude adaptó tus
scripts a este proyecto en tools/runpod/ (README.md, pod.ps1, transport.ps1), probados solo en modo de ensayo.
No hay presupuesto fijado: se le pide a Arturo antes de alquilar.

Objetivo. Poder correr la base 0.501, sin cambios de ranking, sobre un panel arbitrario en un pod de RunPod, medir
tiempo y costo por molécula, y dejar el procedimiento repetible.

Qué hacer.
1. Viabilidad en seco (sin gastar): lista qué necesita el notebook para correr fuera de Kaggle. Imagen (el
   kernel-metadata fija gcr.io/kaggle-private-byod/python@sha256:37c64f...; comprueba si esa imagen o la pública
   gcr.io/kaggle-gpu-images/python se puede usar en RunPod y cuánto pesa), datasets adjuntos (lista completa en
   submissions/hr_exactmass_0495/kernel_c_0501/kernel-metadata.json, incluido el nivel PubChem de ~80 GB), rutas
   /kaggle/input y /kaggle/working, y los datos de la competencia. Los datasets públicos se pueden bajar con
   kagglehub sin credenciales; los datos de la competencia y los datasets privados no: NO copies las credenciales de
   Kaggle de Arturo a ninguna máquina alquilada; propón alternativas (subir solo las consultas del panel, o que
   Arturo ponga él mismo un token en el pod).
2. Plan de costos antes de alquilar: GPU (A5000 comunidad ~0.16 USD/h, 3090 ~0.22, 4090 ~0.34 según la página de
   precios del 12-nov; confirma con GET https://api.runpod.io/v2/catalog/gpus), disco, tiempo de descarga de
   datasets y horas estimadas para 400 y para 1 200 moléculas. Tope duro: 10 USD para esta fase. Pide el visto
   bueno de Arturo con ese número delante.
3. Con el visto bueno: prueba de humo con 12 moléculas (las mismas del modo smoke) y compara byte a byte con la
   salida de Kaggle guardada en submissions/hr_exactmass_0495/kaggle_out/c_base_0501_v1/submission.csv. Si no
   coincide, explica en qué capa diverge antes de escalar.
4. Si coincide: corre el panel de Prompt 1 (o, si aún no existe, las 512 de R10) y entrega las mismas exportaciones.
   Termina el pod al acabar y verifica en la API que no queda ninguno en marcha ni volumen cobrando.

Entregables. Carpeta nueva experiments/codex_runpod_0501/ con PROTOCOL.txt, RUNBOOK.md (comandos exactos),
COSTS.txt (gasto real por fase) y las salidas. Usa tools/runpod/pod.ps1 y transport.ps1 (nombres casmi-...);
si los mejoras, conserva el modo de ensayo y la comprobación del nombre antes de borrar.

Reglas. Ningún gasto sin autorización explícita de Arturo en el momento. Sin envíos a la competencia. No tocar las
carpetas de Claude. No abrir reservas selladas. Nada de NIST. Informar fallos tal cual.
```
