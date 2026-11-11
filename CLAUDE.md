# CASMI 2026 — instrucciones para Claude

**Instrucción vigente de Arturo, 11 de noviembre de 2026.** Leer primero [el traspaso de R78](docs/TRASPASO_20261111.md). Los modelos propios históricos y R77 quedan retirados. Los cronogramas, comandos y recibos antiguos se conservan como evidencia. El nuevo chat retoma la investigación a partir de las instrucciones que dé Arturo. Documentar las pruebas descartadas con hipótesis, controles, métricas y decisión en el historial. Los pesos, cachés y salidas masivas se mantienen locales.

Hablar con Arturo en **español**. Horas en **hora de Perú (America/Lima, UTC−5)**; el reloj de
Windows de esta máquina está en "Central Standard Time (Mexico)" (UTC−6), así que no fiarse de la
hora local del sistema: convertir desde UTC.

## Proyecto

Competencia de Kaggle **Enveda CASMI 2026 — Molecule ID From Mass Spectra**
(`enveda-CASMI26-molecule-id-mass-spectra`), usuario Kaggle `jarturo`. Dado el MS/MS de una
molécula, entregar hasta 25 SMILES ordenados; métrica MRR@25 sobre InChIKey14. Es *code
competition*: se envía la salida `submission.csv` de un notebook/script de Kaggle, sin internet,
≤ 9 h. Límite de envíos 14-dic-2026. 5 envíos por día. Prohibido todo lo entrenado con NIST.
Resumen de reglas y datos: [research/nist_update/COMPETITION.md](research/nist_update/COMPETITION.md).

Leer primero [experiments/STATUS.txt](experiments/STATUS.txt): es la bitácora viva (E1…E11,
puntajes, cupo, pausas y autorizaciones). Añadir entradas al final con fecha UTC; no reescribir
las anteriores.

## Estructura (respetarla)

| Carpeta | Contenido | Git |
|---|---|---|
| `data/` | `train.parquet` (3 GB) de la competencia | ignorado |
| `datasets/<nombre>/` | datasets propios de Kaggle: `dataset-metadata.json` + archivos (wheels) | solo metadata |
| `experiments/<nombre>/` | un experimento: `PROTOCOL.txt`, `run.py`, `check_contracts.py`, `RESULTS.txt`, `results/`, `runs/` | código, textos y JSON; binarios ignorados |
| `submissions/<nombre>/` | notebooks/scripts que se suben a Kaggle (`kernel.py` + `kernel-metadata.json`), `build.py`, salidas descargadas, *ledgers* y `*.lock` de envíos | sí |
| `research/` | notebooks públicos de terceros descargados, auditorías y notas (`nist_update/*.md`) | sí, salvo `external/` y `embedded/` |
| `docs/`, `kaggle/`, `tests/`, `README.md` | contenido de `origin/main`: documentación, pipeline CPU base (`kaggle/casmi26_retrieval.py`) y sus pruebas | sí |
| `upstream/` | copia antigua del mismo repo (commit `58bcf01…`), duplicada con la raíz; no borrar sin permiso | ignorado |
| `runtime/` | paquetes cp312 instalados con `pip --target` por la sesión anterior (Codex). Obsoleto frente a `.venv`; no borrar sin permiso | ignorado |
| `tools/` | utilidades de este flujo (`run_experiment.py`, `kg.ps1`, `hooks/`) | sí |

Los `*.lock`, `*_receipt.txt`, `*_ledger.json` y `watch_state.json` de `submissions/` son evidencia
de envíos ya hechos: no borrarlos ni regenerarlos. Un `*.lock` registra un **intento** (creación
exclusiva): impide repetir la operación, no demuestra que haya tenido éxito. Antes de reintentar,
reconciliar con Kaggle. El contador de cupo de `baseline_audit_e10/runner.py` está desactualizado
(los envíos con error de sistema no cuentan). Los coordinadores (`orchestrate.py`, `runner.py`,
`wait_validate_submit.py`) lanzan notebooks **y envían**: no ejecutarlos salvo pedido explícito.

### Archivos generados: editar la fuente, no el producto

| Generado | Fuente |
|---|---|
| `submissions/small_group_e7/kernel.py` | `build.py`, `group_engine.py`; base `submissions/control_snapshot/casmi26-analog-retrieval-cpu.py` |
| `submissions/v29_e9/experiment/kernel.py` | `build.py`, `evidence.py`, `rerank.py`; notebook base en `research/top_solutions/wangpenghua/` |
| `submissions/v29_e9/load_probe/kernel.py` | `build.py` (no lo regenera si ya existe) |
| `submissions/baseline_audit_e10/{control,fp_a}/kernel.py` | `baseline_audit_e10/build.py`; consume el `kernel.py` generado de E9 |

### Validación local

Partición de referencia: `experiments/patterns_pilot/run_v3/split_manifest.json` (biblioteca de
7437 moléculas; paneles validation 914, evaluation 976, np_eval 250). Las métricas locales
existentes miden piezas (E8: solo generación, MRR@25 ≈ 0.02–0.04; E2 usa la fórmula verdadera) y
**no son comparables con el leaderboard público**. El 0.397 de E9 fue una lectura histórica:
tras el recálculo de Kaggle, la última comprobación archivada del 29-oct registra E9=0.393,
E10=0.390 y E11=0.387; ver `research/review_20261029/ANALISIS.txt` y sus receipts.
No tratar esos registros como una nueva consulta en vivo. Sin mejora demostrada hasta ahora:
preentrenamiento enmascarado (E1), dirección de
energía (E3), parsimonia E9 frente al control E10. No son descartes universales.

## Entorno (verificado el 2026-10-05)

- Windows 10, PowerShell 5.1 (sin `&&`; encadenar con `;`). GPU local RTX 5070 Ti 16 GB.
- Git 2.55, GitHub CLI 2.102 y uv 0.12 instalados con winget. Si una terminal abierta antes de
  la instalación no los encuentra, refrescar el PATH:
  `$env:Path = [Environment]::GetEnvironmentVariable('Path','Machine') + ';' + [Environment]::GetEnvironmentVariable('Path','User')`
- No hay Python de sistema. El proyecto usa `.venv` (CPython 3.12.15 gestionado por uv). Llamarlo
  siempre por ruta: `.venv\Scripts\python.exe` y `.venv\Scripts\kaggle.exe`.
- Kaggle ejecuta CPython 3.13: los wheels de `datasets/` son cp313 manylinux, no sirven en local.
- RDKit local 2026.03.3, la misma versión que fija el scorer.
- `torch` no está instalado (solo lo usa `experiments/patterns_pilot`, que corre en Kaggle).
  Instalarlo solo si Arturo pide entrenar en local.
- La política de ejecución de PowerShell es la predeterminada (Restricted): los `.ps1` se llaman
  con `powershell -ExecutionPolicy Bypass -File ...`.

Recrear el entorno:

```powershell
uv venv --python "$env:APPDATA\uv\python\cpython-3.12.15-windows-x86_64-none\python.exe" .venv
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
```

(`uv venv --python 3.12` falla en esta máquina al crear el enlace de versión menor; usar la ruta
completa del intérprete.)

`data/` tiene los tres archivos oficiales: `train.parquet`, `test.parquet` (visible, 1213 filas) y
`sample_submission.csv` (400 moléculas). Los de `submissions/small_group_e7/smoke/` son sintéticos.
Para volver a bajarlos:

```powershell
.venv\Scripts\kaggle.exe competitions download -c enveda-CASMI26-molecule-id-mass-spectra -f test.parquet -p data
```

## Experimentos locales

Convención existente: una carpeta por experimento con `PROTOCOL.txt` escrito **antes** de
ejecutar (pregunta, datos, métrica, criterio, presupuesto), `run.py`, comprobaciones en
`check_contracts.py`, resultados en `results/` y conclusiones en `RESULTS.txt`. Por defecto CPU,
un hilo, GPU oculta.

```powershell
# esqueleto nuevo
.venv\Scripts\python.exe tools\run_experiment.py mi_experimento --init
# ejecutar con semilla, parámetros y etiqueta
.venv\Scripts\python.exe tools\run_experiment.py mi_experimento --seed 0 --tag base --param k=25 --param alpha=0.2
# otro script de la carpeta, más hilos, argumentos propios del script
.venv\Scripts\python.exe tools\run_experiment.py isomer_ranking --script evaluate.py --threads 4 -- --help
# prueba del entorno (3 s)
.venv\Scripts\python.exe tools\run_experiment.py _env_smoke --tag check
```

Cada corrida crea `experiments/<exp>/runs/<UTC>_<tag>/` con `run.json` (parámetros, semilla,
hilos, commit, sha256 del script, versiones, duración, exit code), `execution.log` y
`metrics.json`, y agrega una línea a `experiments/runs_ledger.jsonl`. El script recibe
`CASMI_SEED`, `CASMI_RUN_DIR` y `CASMI_PARAMS` (JSON) por entorno. `--gpu` habilita la GPU local.

No iniciar entrenamientos largos ni usar la GPU local o la cuota de GPU de Kaggle sin que Arturo
lo pida. Estimar la duración antes de lanzar; si supera unos minutos, ejecutarlo en segundo plano.

## Kaggle

Autenticación: credenciales OAuth en `%USERPROFILE%\.kaggle\` (fuera del proyecto). No leerlas,
imprimirlas ni copiarlas. Si expiran: `.venv\Scripts\kaggle.exe auth login`.

Atajos en [tools/kg.ps1](tools/kg.ps1) (`powershell -ExecutionPolicy Bypass -File tools\kg.ps1 <comando>`):

| Comando | Qué hace | Efecto |
|---|---|---|
| `check`, `submissions`, `limits` | archivos de la competencia, envíos y cupo | solo lectura |
| `kernel-status <slug>`, `kernel-output <slug> <dest>`, `kernel-pull <slug> <dest>` | estado, salidas y código de un notebook | solo lectura |
| `kernel-push <carpeta> [-Gpu] [-TimeoutSec N]` | sube una versión nueva **y la ejecuta** | consume cómputo; con `-Gpu`, cuota T4 |
| `dataset-create <carpeta>`, `dataset-version <carpeta> -Message "..."` | crea o actualiza un dataset propio | sube archivos |
| `submit <slug> -Version N -Message "..." -Yes` | envía a la competencia la salida de una versión ya ejecutada | consume cupo diario |

Tres acciones distintas, cada una necesita su propio pedido:

1. **Subir/ejecutar un notebook** (`kernel-push`): en Kaggle, subir una versión siempre la ejecuta.
   No envía nada a la competencia.
2. **Enviar una submission** (`submit`): toma `submission.csv` de una versión terminada. Antes:
   consultar `limits`, validar el CSV (columnas `molecule_id,smiles`, sin nulos ni ids repetidos,
   ≤ 25 candidatos separados por `;`), anotar el intento en el *ledger* de la carpeta y en
   `STATUS.txt`. Nunca reintentar en bucle; un envío por pedido.
3. **Publicar** (notebook o dataset público): solo con `is_private: false`, y solo si Arturo lo
   pide. Todo lo propio se mantiene privado.

Metadata de los notebooks: `is_private: true`, `enable_internet: false`,
`competition_sources: ["enveda-CASMI26-molecule-id-mass-spectra"]`. Los slugs propios son
`jarturo/casmi26-*`. Línea base reproducida: V29 = 0.397 público (E9/E10).

## GitHub

- Destino único: `origin` = `https://github.com/Arturo-GA/casmi26-molecule-id.git` (privado,
  cuenta `Arturo-GA`). **No crear repositorios nuevos** (decisión de Arturo, 2026-10-05).
- La raíz es un checkout de ese repo: `main` local sigue a `origin/main` (commit `58bcf01`), con
  sus `README.md`, `docs/`, `kaggle/`, `tests/`, `tools/*.sh` y `experiments/exp_000`. Todo el
  trabajo local posterior (`experiments/`, `submissions/`, `research/`, `datasets/`, `tools/`,
  `CLAUDE.md`) está **sin commitear**. `upstream/` es la copia vieja del mismo commit y está
  ignorada.
- Autenticación: se reutiliza la sesión de `gh` de Codex, autorizada por Arturo. En cada terminal,
  antes de usar `gh` o `git fetch/push`:
  `$env:GH_CONFIG_DIR = 'C:\Users\Arturo\Documents\Codex\2026-10-04\https-github-com-arturo-ga-https\work\github-auth'`
  Git usa `gh auth git-credential` como helper solo en este repo. Verificar con `gh auth status`
  (no imprimir la línea del token). Si esa carpeta desaparece, pedir a Arturo `gh auth login`.
- Configuración solo local: `core.hooksPath=tools/hooks` (el *pre-commit* rechaza archivos > 5 MB
  y nombres de credenciales), `core.autocrlf=false`, `core.longpaths=true`, identidad de Arturo.
- En PowerShell 5.1 las expresiones `--jq` con comillas dobles se rompen: usar `--json` y
  `ConvertFrom-Json`.
- El repo es privado; aun así `research/` contiene notebooks de terceros: avisar antes de
  incluirlos en un commit y nunca hacer público el repo sin revisarlo.
- No commitear directo a `main`: rama + pull request. Hay un PR abierto ajeno a este flujo
  (#1, `docs/investigacion-nist`).

Flujo cuando Arturo lo pida:

```powershell
git switch -c exp/<nombre>
git add <rutas concretas>          # no usar "git add ." a ciegas
git status --short
git commit -m "E12: ..."
git push -u origin exp/<nombre>
gh pr create --fill --base main
```

Sin `--force`, sin `--no-verify`, sin reescribir historia publicada.

## Reglas de trabajo

- Autonomía en acciones locales y reversibles (leer, editar código, correr experimentos cortos en
  CPU, consultas de solo lectura a Kaggle/GitHub). Ejecutar lo que Arturo pida sin volver a pedir
  la misma autorización, salvo riesgo o alcance nuevo.
- Requieren pedido explícito: push a GitHub, abrir PR, `kernel-push`, crear/actualizar datasets,
  `submit`, usar GPU (local o Kaggle), borrar o sobrescribir resultados existentes.
- No borrar datos ni resultados de experimentos anteriores; los intentos fallidos se conservan.
- No tocar `C:\Kaggle\RSNA 2026` ni las carpetas de trabajo de Codex en `Documents\Codex`.
- Informar resultados tal cual: una prueba funcional que pasa no es una mejora validada; un puntaje
  público igual a dos decimales no demuestra predicciones idénticas.


## Reanudacion del estudio de isomeros,2026-11-02 19:50UTC

Arturo autorizo continuar entrenamientos. R27 yR28 completaron18modelos enGPU
local,CPU1hilo,usando interpreteTorch existente con-I -B sin modificarRSNA.
R27 presencia no supera descriptores. R28 perdida contrastiva:desarrollo256
formulaoracle/verdaderaenlista,MRR.7584->.7891,Top1147->160;3semillas ycontroles
conIC95 positivos,auditado. En cercanos96,41vs42lineal:limite explicito.
No confundir cifras de componente conLB ni generalizacion de basecompleta.
R29 v1 estaRUNNING enKaggle: jarturo/casmi26-r29-held-base-r28-smoke-gpu.
12consultas/36espectros,Sanpierbestvalidation+PubChemFPNetfold1,maskingidentity.
Payload27hashes ypreflightremoto38.71sPASS;etapa01_held_masked_base.
Ver experiments/r29_held_base_smoke/state.json yRESULTS.txt antes de actuar.
No duplicar envio;R21/R22 yconfirmacionfold0siguen cerrados. No automatizaciones
ni submissions nuevas. Los archivos de Claude paralelo no fueron modificados.


Actualizacion2026-11-02 20:42UTC:R29 terminoauditable26m12s,base12/12->R28
12/12,MRR1->1,0liderescambiados. IntegracionPASS,sinmejorademostrada;12casos
saturados. No relanzarR29niampliarautomaticamente256. R30nuevo diagnostico
local estaenpreparacion(pid16288,consultarstate):reusaR10externo512,414M+H
yCEdesconocida;marginalizacion20/40/60,controlesfijos. Sin reentrenar,niKaggle
nisubmission. R10históricoesdesarrolloobservado,noreservanueva. Ver
experiments/r30_cached_external_transfer/state.json antes de duplicaracciones.


Actualización 2026-11-02T21:35:08.269995+00:00: R29 Kaggle COMPLETE confirmado en vivo; base12/12 y R28 12/12, sin ganancia. R30 terminó en9m19s y pasó auditoría:414compatibles,Top1165->165(4corregidos/4dañados),MRR.471594->.473859,IC95delta[-.005258,+.009814];control de descriptores.474462. No adoptar R28 con esta evidencia. Modelos fijos, no entrenamiento nuevo ni submission; no hay proceso R30 activo. R27fold0 y R21/R22 siguen sin abrir. Resultados y siguientes pasos propuestos en experiments/r30_cached_external_transfer/RESULTS.txt y NEXT_STEPS.txt.


2026-11-02T22:03:29.393577+00:00 R31 LOCAL GPU PILOT RUNNING: user authorized full-spectrum/structure pilot.9974fit(1782realclose+8192general),141val/128evaluation with disjoint63/62scaffolds and no R28-trained scaffold exposure;allfolds2-4.30971candidategraphs,7.754Mfullpeaks,no top-k.4arms(linear/descriptors/graph/graph_aug)x3seeds,fromscratch,pairedaugmentation calibrated830fitrepeatconditions/283identities. GPU5070Ti preflightPASS(CPU/GPU/order/learning/reload/worstlength),peak.899GiB;inputaudit21pins/64graphs/24rawspectra,zero cross-split identical queries. FP16overflow caught in preflight, fixedBF16train/FP32eval;failed smoke logs preserved,no maintraining retries. ETA15-30mintraining+20-40minaudit,4htrainingcap,CPU1/GPU6GiB. Single newR31run.py->train->infer->evaluate, session62586; checkrun_state/state before any action,do notduplicate. NoKaggle/submission;R27fold0/R21R22remainunopened. Enveda has0P/B/Si/Se/I infold234;no claim about those rare elements.


2026-11-02T22:23:24.422578+00:00 R31 COMPLETE_AUDITED_NOT_ADOPTED:12fromscratchmodels/9974fit(1782close+8192general),141val/128evaluation,62evaluation scaffoldsdisjointandnotseenR28. Full7.754Mpeaks,3CE,H+,Enveda. Training610.7s,GPU0.893GiB,CPU1. EvalMRRgraphaug0.738281,graph0.756510,descriptors0.738281,linear0.746094,R280.765625;augmentationEstablished=False. Gates=COMPONENT_IMPROVEMENT_NOT_ESTABLISHED. Fixed closedcandidate pilot,notfullbase/LB/generation;0P/B/Si/Se/I. Numerical+ranking+bootstrap auditsPASS. NoKaggle/submission;R27fold0/R21R22unopened. Noactiveprocess;seeR31/RESULTS.txt.


2026-11-02T22:24:35.119912+00:00 R31B LEARNING CONTROL RUNNING:6GPUmodels,3seeds;FP32_original duplicatesR31graph curriculum withFP32,FP32_pairs uses reciprocal real positivepairs aftersame2warmupepochs. OnlyR31fit/val;never re-score128evaluation. Motivated bytrainingitselfnear chance and BF16erasing48/256margins;not proven solecause. ETA15-25min,hard2hGPU/6GiB/CPU1;session82163,single newrun.py,checkstate before actions. R31primary completed/auditednegative,artifactsimmutable. NoKaggle/submission,R27fold0/R21R22untouched.


2026-11-02T22:33:41.041483+00:00 R31B COMPLETE AUDITED DIAGNOSTIC ONLY:6FP32graphmodels,341.2sGPU,0.943GiB,CPU1. Same16epbudget,first2epochs matchedexactly. FP32originalfitTop1126.00/256,val70.00/141;FP32pairsfit129.67,val68.67. Validation chooses checkpoints,notconfirmation. R31evaluation128NOTrescored. All realpairs/pins/warmup/replay/CPU-GPUauditPASS;noKaggle/submission/R27fold0/R21R22. No activecontrolprocess. SeeR31B/RESULTS.txt.


2026-11-02T22:55:14.3195972Z POST-R31 REPRESENTATION REVIEW requested by Arturo: audited limited scale (303977 graph parameters, no pretraining, 2880-3072 steps per graph model). CPU-only representation capacity audit on existing fit/validation: descriptors tied to a rival in 1528/1782 hard fit and 122/141 validation queries; Morgan1024 zero identical-rival ties, median16 different bits. Perfect-representation diagnostic is NOT prediction accuracy/inferability. No new evaluation labels or training. Revised design: pretrained spectral representation, multitask structural targets, soft candidate retrieval, calibrated recall, then close-isomer refinement; RL discussed as training/search strategy with explicit rewards, not a substitute for evidence. MIST/DreaMS primary sources reviewed, no weights adopted. See docs/DISENO_REPRESENTACION_MULTITAREA_POST_R31.txt and research/r31_representation_review_20261102/. No new GPU/Kaggle/submission; R27/R21/R22 reserves untouched.



2026-11-02T23:17:12.3420028Z R32-R37 PLANNING ONLY requested by Arturo before starting: detailed schedule saved in docs/CRONOGRAMA_REPRESENTACIONES_R32_20261102.txt. T0 is a future start instruction; first evaluated development version estimated48-72h, campaign conclusion5-7calendar days conditional on gates and resources,6-9days if local-only. GPU work planning sum43.5-73.5h, rounded45-75h, NOT verified Kaggle quota. Live local inventory: RTX5070Ti16303MiB,452MiBused,0percent utilization,noPython jobs;47.7GiBdiskfree. New disk budget15GiB/keep20GiBfree,CPU1/localVRAMinitialcap6GiB. Data censes, exclusions, task/model sizing and per-device timing still required in futureR32. Reserved data remain unopened. No new experiment/preflight/GPUtraining/Kaggle/submission/automation was launched. Do not start the plan from prior authorizations while the current instruction is planning-before-start.



2026-11-02T23:33:50.5966659Z R32 DAY1 STARTED by explicit user authorization at23:19UTC/18:19Peru. Metadata census running locallyCPU1, PID9336/session42862; read state before any retry. Initial path-separator error before data processing archived in checks/census_attempt1; fixed before main census. Official train SHA verified. Kaggle live quota20.50hGPUremaining/30h, refreshAt raw2026-11-07T00:00:00; R29/R23COMPLETE,R21ERROR unchanged, no new notebook. New hierarchical spectral model implementation in progress, no GPU preflight yet. ETA8-16hDay1,preflight<=30min,VRAMcap6GiB,15GiBnewdisk/20GiBfree. Only official train, existing reserves unopened. See experiments/r32_representation_foundation/.



2026-11-03T00:07:28.410676+00:00 R32 DAY1 COMPLETE_AUDITED_TECHNICAL: 113228 fit identities / 631801 spectra; 4096 development / 22139 spectra; 1024 own confirmation reserved. Identity/scaffold disjoint. 16,417,911 parameter hierarchical spectrum encoder, 4096-bit + 105-property heads. Input audit, CPU/GPU FP32, masked-channel/layout invariance, controlled learning, exact resume, 56400-peak backward and per-query objective audit PASS. GPU technical sessions 202.656s total (<30min); peak allocated 0.924GiB / reserved 1.256GiB, CPU1. 8192-identity / 16384-view benchmark projects 4.59h for 8 identity epochs; plan 6-8h R33 local, not a measured Kaggle ETA. Kaggle 20.50h available at inventory; no remote launches/submissions. Rare support P1986 / I158 / B15 / Si15 / Se2; no generalization claim. R27/R21/R22 reserves unopened; one protected spectral duplicate identity excluded. R33 NOT STARTED; technical weights discarded/not reusable as scientific initialization. See experiments/r32_representation_foundation/RESULTS.txt, R33_PROTOCOL.txt, DAY1_FREEZE.json. No active R32 process; current authorization was day1.


2026-11-03T01:03:25.181354+00:00 R33 SCIENTIFIC TRAINING STARTED AND VERIFIED: explicit user authorization to start R33 now, external rare-molecule specialist deferred. Local RTX5070Ti, CPU1, FP32, GPU cap6GiB. Fresh seed32033; 16,417,911 total / 13,450,510 trainable parameters (structural heads reserved for R34), plus independent acquisition-only control675038 parameters. R32 data unchanged:113228fit identities, 631801spectra,4096development,1024confirmation untouched.8full identity epochs,2rotating views,1811648presentations,57467steps. SmokePASS:worstpair62840peaks,exactresume both optimizers, metadata control ignores peaks, evaluation/training loss agreement. Worker PID2452, launcher PID8956, fresh start2026-11-03T01:01:28.3650317Z; actual step300, 0.273s/step, remaining compute projection4.34h; retain6-8h full execution estimate,10hcap. Initial validation and initial/last checkpoints written; checkpoint every1000steps+epochs. ONE process holds training.lock; no automatic retries. Read R33state/training_error/receipt before actions. No Kaggle launch/submission/newexternaldata/NIST; reserved R27/R21/R22 unopened. On completion inspect TRAINING_COMPLETE.json and learning_curve; structural probe still required, no molecular-identification claim from pretext losses. External source plan in R33/EXTERNAL_RARE_NEXT.txt.


2026-11-03T08:41:20.715424+00:00 R33 PRETRAINING COMPLETED AND AUDITED: finished2026-11-03T05:31UTC/00:31Peru, 4h29m,8epochs,57467steps,1811648presentations,606596unique records in replayed plan. 4096development identities/3519scaffolds. Final masked-mass loss5.179276 vs acquisition5.561986 (6.88% reduction), rare129 5.32%, close258 6.52%. These are pretext losses, NOT identification accuracy. Final contrast.074714 vs1.116815; negatives not restricted to isomers. Best epoch8. Checkpoint/code/plan hashes and9metric aggregations PASS; no training errors. No active process/GPU free. Structural heads untrained and structural probe PENDING; no new GPU run, Kaggle submission, external data or confirmation access. See R33/RESULTS_PRETRAINING.txt and PRETRAINING_REVIEW.json. Do not restart completed train.py.

2026-11-03T09:37:02Z R33 STRUCTURAL PROBE READERS TRAINED: authorized next step after pretraining. Protocol and hashes frozen before fitting; 32768 fit / 4096 internal checkpoint selection / 4096 outer development, identity/scaffold disjoint for readers. Four frozen feature arms: pretrained, same random architecture, trained acquisition-only encoder, raw acquisition; identical linear fingerprint4096/property105 readers, 30 epochs each, no backbone updates. Feature extraction179.1s; all readers91.281s, peak allocated0.762GiB, CPU1. Predictions/evaluation/audit pending. Conditional formula diagnostic only: answer-present catalogue117324,3556 queries with multiple candidates; no full0.479/Kaggle score, no R34 full training, external data or sealed-confirmation access. R32 own reserve/R27fold0/R21R22 unchanged. Work in experiments/r33_structural_probe; do not restart completed train_readers.py.


2026-11-03T09:43:12.294753+00:00 R33 STRUCTURAL PROBE COMPLETE_AUDITED_NOT_ESTABLISHED: four frozen encoders/readers,32768fit/4096internal/4096development,30epochs each; reader GPU91.281s,peak0.762GiB,CPU1. Conditional true-formula catalogue3556queries: pretrainedMRR.291800/Top1 13.5578%, random-encoder-trained-reader.299140/14.7741%, acquisition.284172/13.3399%; pretrained-minus-randomMRR-.007340 CI[-.012146,-.002484]. FPMacroAP.033807 vs random.034213. Close56Top1 10vs9,not established; rare67 no gain.342 matched swaps affect both spectral encoders,metadata unchanged. Audit36pins/40960rankings/120AP/20480losses/512CPUqueries PASS. Development already observed,answer-present true-formula diagnostic,NOT baseline0.479/LB/independent confirmation. R33 pretraining benefit NOT adopted; next R34 supervised backbone comparison remains to implement/benchmark,NOT launched. No active local process,Kaggle/submission/externaldata/automation;R32reserve/R27fold0/R21R22 unopened. Results and revised next steps: experiments/r33_structural_probe/RESULTS.txt and NEXT_STEPS.txt.


2026-11-03T10:47:59.504076+00:00 R34 SCIENTIFIC TRAINING STARTED AND VERIFIED: explicit launch request. LocalRTX5070Ti,CPU1,FP32,6GiBcap; 106531supervisedfit identities/63819scaffolds,4096internal selection,4096observed outerdevelopment; exclude6697R32fit identities sharing internal scaffolds. 89246fit with nonidentical-fingerprint formula rivals,4472with close same-scaffold rivals. Two spectral arms: R33 initialization vs original random initialization, 15,545,113trainable parameters each; independent acquisition-only control3,078,121parameters. Full spectral encoder plusFP4096/property105/true-formula candidate loss, 8identityepochs,54062pairedsteps,1704496viewpresentations perarm. No formula/ID/source as predictor input. Inputaudit4,322,752negative targets/17sourcepins; technical reciprocal4formula-pairs learned8/8R33 and7/8scratch (FIT only,notgeneralization); CPU/GPU,metadata invariance,candidate-order invariance,exactresume,worst62840peakspair,and24evaluation ranking replays PASS. Technical weights not used scientifically. Benchmark0.5108s/pairedstep projects7.67h; retain8-10h total execution estimate,16h save-and-stopcap. LauncherPID7272,workerPID8060,actualstep100,observed0.512s/step,remainingcompute7.68h. One training.lock,checkpoint every1000steps, no automatic retry. Best checkpoint selected only by internalMRR/BCE; outerdevelopment onceaftertraining, then fixed metrics saved pending independent audit. R33 saw internal identities in unsupervised pretraining; outerdevelopment already observed,notconfirmation. No Kaggle/submission/externaldata/NIST/automation; R32confirmation/R27fold0/R21R22 untouched. Read experiments/r34_structural_finetuning/state.json and receipt before further actions.


2026-11-03T18:38:35.664768+00:00 R34 FINISHED, PENDING INDEPENDENT AUDIT: both spectral arms and acquisition control completed; frozen internal checkpoints evaluated on observed development. Results in experiments/r34_structural_finetuning/development_results.json; verify before interpreting. No confirmation/submission.


2026-11-03T19:07:36.330537+00:00 R34 COMPLETE_AUDITED_POSITIVE_DEVELOPMENT: completed13:38Peru,7h53m including final analysis;8epochs/54062pairedsteps/1704496views perarm. Outer observeddevelopment4096,3556closed true-formula queries: pretrainedMRR.649249/Top1 48.6270%/Top3 77.3771%;scratch.508130/33.4133%/61.5728%;acquisition.322282/16.8497%/38.6257%. PretrainingdeltaMRR+.141118CI[+.130622,+.151588];same supervised budget,extra4h29pretraining,NOT equal totalcompute. Close56Top1 16vs10;deltaMRR+.109710CI[+.041830,+.185185]. Rare67NOgain:Top1 38.6816%vs42.4129%scratch/43.9055%acquisition. Matched342spectral swapsMRR.554517->.113123;acquisitionunchanged. Audit62frozen/sourcepins/9predictionpins/32768rankings/allAPsklearn/16384losses/10clusterCIs/150GPUreplays PASS;24CPUquery metrics unchanged,one control candidate-order change and CPU logit tolerance caveat recorded;own independent calculation,notexternalreview. Initial sources/sharedheads and selectedepochs8/8/7 verified. Development already observed,answer present byconstruction;NOT independentconfirmation,openretrieval,fullbase or Kaggle score. R32confirmation/R27fold0/R21R22 unopened. No active training,submission,externaldata,automation or R35launch. RESULTS.txt/NEXT_STEPS.txt and COMPLETED_REVIEW.json saved in experiments/r34_structural_finetuning.


2026-11-03T19:31:26.7301441Z R35 STARTED AND VERIFIED: explicit user authorization. Actual start2026-11-03T19:30:33UTC/14:30Peru; launcherPID4736,workerPID4048. Protocol/code/42input pins frozen before science; technical checks6prediction files,public train cache277566SMILES,10adducts vs independent implementation(max5.1e-9Da),mass windows,60synthetic rankings,ties/empty pools/calibration PASS. Public catalogue official train structures + COCONUT738827raw rows, neutral organic3-100heavy atoms; deduplicate metric keys, max across public tautomers. Blind retrieval precursor/adduct-only10/20/30ppm; main20ppm. Frozen R34pretrained/scratch/acquisition logits,frequency prior,mass-only; observeddevelopment4096 + internal4096 for confidence. No formula gold or per-query answer insertion; whole official train contains query structures by provenance,not novel-structure coverage. COCONUT-only diagnostic counts absences. Canonicalization benchmark projects9.58h before duplicate savings; ETA8-12h,CPU1,GPUfree,offline,SQLite progress every1000rows. One locked runner; no automatic retry,submission,Kaggle,new training or automation. ReservesR32/R27fold0/R21R22 unopened. On completion inspect results and audit before adoption; strong0.479 increment still pending. Claude prompt research/CLAUDE_PARALELO_R35_CATALOGO.txt; Claude writes only own research folder. Reconcile state/receipt before further actions.


2026-11-04T03:49:40.145921+00:00 R35 COMPLETE_AUDITED_POSITIVE_DEVELOPMENT: actual runtime7h59m, ended3Nov22:29Peru. Catalogue725059representations/707716metricidentities; publictrain+COCONUT. Observeddevelopment4096,20ppm,median179candidates; R34pretrainedMRR.337024/Top1 18.9414%/Top3 39.3742%/Recall25 84.0465%;scratchMRR.189164/Top1 8.1857%/Recall25 67.1519%;acquisitionMRR.079925. DeltaMRR+.147860CI[+.139125,+.156542],same supervised budget not equal totalcompute. Swapped342MRR.323094->.040746;metadataunchanged. Own audit108pins/258048rankings/3570aggregations/27CIs/10calibratorsPASS; prior1920label-free score/filterreplaysPASS. Posthoc formulaoracleMRR.536718/Top1 38.4910%;2459of3315wrong cases have an other-formula predecessor,856onlysameformula;not a deployable result. Unioncoverage4096/4096 andwindow4095/4096 are preselected/knowncatalogue,not generalizablecoverage evidence. COCONUT222/4096 (external preliminary218 unresolved). Rare129not significantlybetter thanacquisition. Notfull0.479comparison/Kaggle/independentconfirmation. Reservesunopened. Noactiveprocess/submission/R36/automation. REVIEWED_RESULTS.txt,NEXT_STEPS.txt,COMPLETED_REVIEW.json saved; recommend cached composition-head test before furthertraining.


2026-11-04T04:21:23.9863527Z R36 STARTED_AND_VERIFIED: explicit user authorization after R35. LocalCPU1,offline,no new neural training or GPU; actual start04Nov04:18:06UTC/03Nov23:18Peru,launcher19212,worker7544. Soft composition compatibility using existing R34properties with fixed R35fp/catalog/20ppm/two views;9element heads with>=100fit positives,CNOFPSClBrI;unsupportedB15/Si15/Se2 not penalized. SameFP plus spectral/acquisition/scratch counts or mass-distance controls; lambda grid0,.125,.25,.5,1,2,4,8,16. Internal hash-scaffold split A2095(35rare)/B2001(22rare),weight and method chosen only A; B gate before any new R36development scoring. Observed-mass/adduct/instrument permutation3351internal queries, no formula used. Source/code47pins and technical checks PASS. Build725059candidate-count vectors (~4min benchmark),estimated scientificcompute10-25min plus audit. On failure no automatic retry. No sealed reserve access or Kaggle action from R36; separate public0.479/0.480 work by other chat remains separate. Do not modify frozen R32-R36 inputs or launch duplicates. Read state/receipt before actions.


2026-11-04T04:34:09.550756+00:00 R36 COMPLETE_AUDITED_POSITIVE_MASS_CONTROL: scientificcompute4m28s,CPU1,offline,nonewtraining/GPU. InternalA2095 selected mass_distance16 (uppergridboundary),spectralcounts.125,acquisition0,scratch0; B2001 passed beforedevelopment. Observeddevelopment4096 sameR35catalog/20ppm: red+masaMRR.476910/Top1 31.5086%/Top3 56.8486%/Recall25 92.2279%; R35.337024/18.9414%/39.3742%/84.0465%. DeltaMRR+.139886CI[+.132422,+.147372]; operationalTop1 780->1293. Compositiononlydelta+.003063; vspermutation B+.000160CIcrosses0,dev+.001983CIpositive,notconsistent; farbelowmasscontrol. No goldformula input; isomer discrimination NOT established bymass. Own independentaudit72hashes/112002rankings/38CIs/512atomcounts/96queryrawreplaysPASS. Knowncatalog answers and massqualitypreselection limitgeneralization; observeddevelopment,NOTpublic0.479orKagglescore. No R36Kaggle/submission/automation; otherchat0.479/0.480workuntouched. Reservesunopened. ADOPTED_COMPONENT/REVIEWED_RESULTS/NEXT_STEPS/COMPLETED_REVIEW saved. Recommend fixed-candidate incrementaltestagainststrongpublicbase beforemoretraining; R37notlaunched.


2026-11-04T05:15:30.861654+00:00 R37 COMPLETE_AUDITED_NEURAL_INCREMENT_NOT_ESTABLISHED: cached fullpublic0.479 R10,512external/875spectra;128cal/384observedeval scaffold-disjoint. Same expanded pool median70metricidentities (25finals preserved),177unsupported identity-pairs fixed,1libraryprotectedquery. R34three frozen checkpoints,all spectra averaged,unknownCE keptunknown. Actualscientificrun05:05:09-05:05:39UTC,30s;GPUinfer19.66s,0.125GiB,CPU1,nonewtraining. All neural fusion weights selected0 (calgains belowpreinscribed.002). Massalpha.35 selected; evalbaseMRR.421494/Top1 132/384/R25 251, mass.427735/134/253; deltaMRR+.006241CI[-.000578,+.013513],NOTestablished. No adoption/submission. SoloFPdiagnosticMRR.081110; domain/novelidentity causes notisolated. Zeroowntrainingkey/exactspectraloverlap;339/512rawMurcko scaffoldseen (notallnewscaffolds). Ownaudit63pins/196554scores/26112rankings/46CIs/875rawspectra/512FPs/36external+18originalR34GPUreplaysPASS; mass-only exactties numericallyfragile:571groups221queries,rounding diagnosticfixedalpha changes214orders butTop1still134. Rawresults preserved,controlnotadopted. LiveKaggleread duringprep:57962347COMPLETE0.479,57965262PENDING;otherchatworkuntouched. R37noKaggleaction. R32/R27fold0/R21R22reservesunopened. RecommendedR38pairedCE/instrumentmissing audit beforetargetedaugmentationtraining;R38notlaunched. See experiments/r37_strong_base_transfer/REVIEWED_RESULTS.txt,NEXT_STEPS.txt,DECISION.json,COMPLETED_REVIEW.json.


2026-11-04T06:21:38.353854+00:00 R39 COMPLETE_AUDITED: paired 32768fit/2epochs/4169steps/131072views per arm; 35.62min, GPU1.041GiB, CPU1. Own status POSITIVE_ROBUSTNESS_COMPONENT, hidden dropout-minus-clean MRR {'delta': 0.23127974191782896, 'ci95': [0.22154590783467137, 0.241092800362828]}; clean guards {'initial': {'mrr': True, 'top1': True}, 'clean_continue': {'mrr': True, 'top1': True}}. External fixedalpha.10 status EXTERNAL_INCREMENT_NOT_ESTABLISHED; dropout-minus-publicbase MRR {'delta': 0.00048213486392834217, 'ci95': [-4.5129039420233795e-06, 0.001144253136298376]}. No public promotion/submission or sealed access. Cycle R30-R39 COMPLETE; R40 not launched. See R39 REVIEWED_RESULTS/COMPLETED_REVIEW and docs/CIERRE_R30_R39_20261104.txt.
