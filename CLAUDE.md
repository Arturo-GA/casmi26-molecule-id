# CASMI 2026 — instrucciones para Claude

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
**no son comparables con el 0.397 público**, que es del pipeline V29 completo y solo se mide en
Kaggle. Sin mejora demostrada hasta ahora: preentrenamiento enmascarado (E1), dirección de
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
