# isolayer_0520 — el 0.520 público más la capa de isómeros protegida (privada; v1 subida y enviada el 5-dic)

Construida el 3-dic-2026 a partir del estudio `experiments/sigbench_20261202` (PROTOCOL.txt, Enmiendas 9-20;
RESULTS.txt, secciones 8.6-10). El 3-dic, con aprobación de Arturo, se subieron a Kaggle el dataset privado y los dos
kernels de humo en CPU. **La variante con GPU se subió el 5-dic a las 00:11 UTC (versión 1) y su salida se envió
a la competencia a las 01:06 UTC (envío 59369484; puntaje pendiente).**

## Qué cambia

Es una copia del notebook público «CASMI26 LB 0.520 | v66ag + Overlay + ICE+GL» (kozykappa, versión 6). Su huella está
fijada en `submissions/v66ag_0520/BASE_SOURCE_SHA256.txt` y sus 37 celdas quedan idénticas byte a byte. Se le añade
**una celda al final**, después de ICE+GL (`isolayer_cell.py`). En cada grupo de candidatos con la misma fórmula dentro
del top 25 final:

- el líder de librería del grupo (mayor `lib_max` del motor, > 0 y al menos 0,05 por encima del segundo) conserva su
  puesto;
- los demás miembros que tienen puntaje IR2L se reordenan **en los puestos que ocupan** por
  `z(1/puesto) + 2·z(IR2L)`;
- los miembros sin puntaje (fuera del pool de Engine 1) conservan su puesto (Enmienda 19). En la corrida de commit
  pública del 0.520, solo el 65 % de los miembros de grupo está en ese pool (puestos 2-5: 35 %).

IR2L es un ranker de isómeros LightGBM. Usa los 80 rasgos de Engine 1, fr_pub, NP-likeness y el paquete BUN2 de
señales espectrales (BT, BTML, FR, K01). El conjunto de candidatos nunca cambia.

## Evidencia en el banco (no comparable con el leaderboard)

| Prueba | Base A (con librería, como Engine 1) | Base B (sin librería) |
|---|---|---|
| Mezcla de clases de P (0,16·S1 + 0,84·S2), semillas (4,5) / (6,7) | +0,0011 / +0,0007 (IC95 cruzan 0) | +0,0565* / +0,0583* |
| Clase 1 de P (S1) | -0,027* | -0,043* |
| Capa **después** de ICE+GL, P-S2 (Enmienda 18) | +0,0062 [-0,0002,+0,0155] | +0,0726* |
| Capa después de ICE+GL, F1-S2 (panel limpio para ICE/GL) | +0,0007 (ns) | +0,0127* |

Lectura: no hay daño esperado si el 0.520 ordena dentro de la fórmula como la base A, y la ganancia es grande si lo
hace como la base B. El banco no puede decir cuál de las dos describe al 0.520; solo un envío lo dice. La capa no se
solapa con ICE+GL: conserva el 83-97 % de su ganancia después de la fusión.

## Contenido

| Archivo | Qué es |
|---|---|
| `build.py` | genera `kernel/` (notebook + metadata) y la carpeta `datasets/casmi26-isolayer` (code/, MANIFEST.json); no sube nada |
| `push_gpu.py` | sube la variante con GPU una sola vez, después de comprobar hora, cuota, hashes, metadata y dataset; crea `kernel_push_gpu_v1.lock` y deja `kernel_push_gpu_v1_receipt.txt` (`--check-only` para simular) |
| `submit_gpu.py` | envía a la competencia la salida de la versión 1 una sola vez, después de comprobar estado, salida, CSV, registro de la celda isolayer y cupo; crea `submission_gpu_v1.lock`, `submission_ledger.json` y `submission_gpu_v1_receipt.txt` (`--check-only` para simular) |
| `isolayer_cell.py` | la celda nueva: lanza el runner en su propio proceso con presupuesto (≤ 55 min; se salta si quedan < 20 min) y `PYTHONHASHSEED=0`; solo reemplaza `submission.csv` si la salida pasa la validación |
| `isolayer_run.py` | runner: grupos → rasgos del motor → emparejamiento por clave → señales → IR2L → capa → validación → escritura atómica |
| `engine_features.py` | rasgos de Engine 1 por candidato, como el constructor del banco (FPNet fold-safe en float32, sin exclusión de librería) |
| `deploy_signals.py`, `fit_signal_state.py` | señales desplegables (fr_pub, NP-likeness, BT, BTML, FR, K01) y ajuste de su estado |
| `isolayer.py` | la capa (`layer_one`) y la carga de los modelos IR2L |
| `train_ir2l.py` | entrena IR2L (4 semillas) con todas las filas ISO del banco |
| `test_*.py` | pruebas locales (abajo) |
| `smoke_engine/` | kernel CPU de humo para probar `engine_features.py` en Kaggle (40 moléculas del test visible) |
| `build_smoke_full.py`, `smoke_full/` | kernel CPU de humo **completo** (`jarturo/casmi26-isolayer-full-smoke`). Corre `isolayer_run.py` del dataset igual que la celda, con la misma imagen Docker del 0.520 y RDKit 2026.03.3 instalado como lo instala el 0.520. Usa las 40 primeras moléculas del test visible: las 12 que el 0.520 procesa completas en su corrida de commit llevan sus propias listas (`smoke_full/inputs/`) y las otras 28 listas de `small_group_e7`. En total son 107 grupos y 932 miembros |
| `test_smoke_replay.py` | réplica local de una corrida de humo de Kaggle: vuelve a correr señales, IR2L y capa con los rasgos del motor de Kaggle y compara auditoría, señales e IR2L por miembro y listas finales. Con `--engine-smoke` compara además el motor entre las dos imágenes |

Dataset privado `jarturo/casmi26-isolayer`, versión 1, creado el 3-dic a las 19:32 UTC desde la carpeta local
`datasets/casmi26-isolayer` (16 archivos, 9,8 MB): `code/`, `model/` (IR2L + `feature_spec.json`) y `state/` (tablas
BT, modelos BTML, NP_Score de RDKit con su licencia). Se subió con `kaggle datasets create -p . --dir-mode zip` desde
la carpeta, porque `kg.ps1` no sube subcarpetas y con `-p datasets\...` la CLI 2.2.4 falla en Windows. Kaggle
descomprime los `.gz` al procesar los zips: `state/btml_truth.txt.gz` llega como `state/btml_truth.txt`.
`deploy_signals.load_state` acepta las dos formas.

## Pruebas locales

- `test_isolayer_layer.py`: la capa reproduce la simulación del banco (0 de 2827 consultas difieren, bases A y B).
- `test_engine_spectra.py`: espectros del motor bit a bit idénticos a los del banco (300 consultas, 1834 espectros);
  conversión del test visible completa (400 moléculas, 1213 espectros).
- `test_deploy_signals.py` (escrito por el subagente; informe en `parity_deploy_signals.json`): en las 24 033 filas
  de P, 8 de las 10 señales son bit a bit iguales al banco en el 100 % de las filas. `kn_w4` y `kx_xiso` coinciden en
  el 99,3 % y el resto difiere ≤ 6,9e-16 (residuo de numba con fastmath). El patrón de NaN es el mismo y la librería
  K01 es idéntica a la del banco.
- `test_isolayer_run_e2e.py 40 20`: runner completo sobre 60 consultas del banco, con los rasgos del motor tomados del
  banco y el 30 % de los miembros quitado del motor (simula candidatos fuera del pool). Los 431 miembros sin rasgos
  conservan su puesto. Las 7 señales sin exclusiones salen bit a bit iguales al banco; las K01 difieren a propósito
  (el banco excluía el grupo de la consulta). Las listas sin grupo quedan intactas. Señales en 22 s, runner en 56 s.

## Verificado en Kaggle (CPU, 3-dic 19:37-19:45 UTC)

- `jarturo/casmi26-isolayer-full-smoke` v1, imagen fijada del 0.520 (Python 3.13.16, numpy 2.1.3, pandas 2.3.3,
  numba 0.61.2, LightGBM 4.6.0, RDKit 2026.03.3, torch 2.11.0). Terminó con estado ok en 444 s: caché de espectros
  construida en 159 s, motor 40/40 a 3,4 s por molécula, señales en 90 s. Emparejó 780 de 932 miembros (en las 12
  listas del 0.520, el 65 %) y las 10 señales salieron finitas. Cambió 39/40 listas, ningún top 1, y todas son
  permutaciones.
- `jarturo/casmi26-isolayer-engine-smoke` v1, imagen más reciente: motor 40/40, 3,6 s por molécula.
- `test_smoke_replay.py` (salidas en `experiments/sigbench_20261202/data/smoke_{full,engine}_v1/`, informe en
  `results/smoke_replay/smoke_full_v1.json`): PASS. La laptop reproduce las mismas listas finales; IR2L, lib_max y
  pid son bit a bit iguales y las señales difieren ≤ 8,9e-16. Entre las dos imágenes, 85 de 98 rasgos del motor son
  idénticos y los otros 13 difieren ≤ 3,8e-6 (redondeo float32).
- Tiempo de las señales: unos 40 s fijos más 5,2 s por cada 1000 candidatos en la laptop, y Kaggle va unas 2 veces
  más lento. Para un test oculto completo (~7400 candidatos) son ~3 min, dentro de la reserva de 12 min.

## Verificado en GPU (Runpod, 3-dic 20:41-21:34 UTC; Enmienda 21)

Pod con RTX 2000 Ada, Python 3.13.16 con las versiones de la imagen del 0.520 y torch 2.11.0+cu130, 4 núcleos por
corrida y sin train.parquet: la caché de espectros tenía que reutilizarse. Costo ~US$0,21. Detalle en
`experiments/sigbench_20261202/RESULTS.txt`, sección 11.

- La celda (`isolayer_cell.py`), ejecutada tal cual en modo de puntuación con el presupuesto completo, termina con
  estado `written` en 369 s. El motor procesa 400/400 moléculas en GPU (0,74 s por molécula; la caché se reutiliza
  en ~5 s) y las señales tardan 35 s.
- Con la misma semilla de hash, los rasgos del motor en GPU y en CPU coinciden ≤ 1,5e-5. A escala (400 moléculas,
  semillas aleatorias) la auditoría es idéntica y solo 1 lista difiere, sin cambiar el top 1.
- El motor casmi etiqueta cada espectro fusionado con su adducto más frecuente. Si hay empate, decide el orden de un
  `set`, que cambia de un proceso a otro (4 de las 400 moléculas del test visible). Por eso la celda pasa
  `PYTHONHASHSEED=0` a su runner y la corrida es reproducible. Es un cambio solo del notebook; el dataset v1 no
  cambia.
- Corte por tiempo: con el plazo del motor a 1 min se procesan 54 moléculas. Las 346 restantes quedan como entraron
  y todas las listas siguen siendo permutaciones.
- Proyección para Kaggle: ~10-15 min de motor en GPU más ~3 min de señales para el test oculto. La celda cubre todo
  el test si el 0.520 termina antes de ~8,2 h; entre ~8,2 h y 8,33 h procesa una parte, y después no corre.

**Sin verificar:** el tiempo que deja el 0.520 en su corrida de puntuación y la T4 de Kaggle en sí (la proyección
escala por la CPU).

## Corrida de commit en Kaggle (T4, 5-dic, versión 1)

Subida a las 00:11 UTC; terminó entre las 00:57 y las 01:02 UTC. En el commit, el 0.520 procesa completas 12
moléculas y la celda corre sobre esas 12 (`--max-mols 12`). Salida en `output_v1/` (`submission.csv`,
`submission_pre_isolayer.csv`, `isolayer_audit.json`, `kernel_logs.txt`, `OUTPUT_FILES.txt`).

- Celda `written` en 129 s. Motor en `cuda`: 12/12 moléculas, 2,8 s por molécula, caché del 0.520 reutilizada.
- 293 miembros de grupo, 66 emparejados con filas del motor (23 %). En el humo, con las listas del commit público,
  era el 65 %. Las 12 listas de esta corrida difieren de las del humo (comparten 6-17 de 25 candidatos y el top 1
  cambia en 11 de 12), y la menor cobertura viene de ahí, no del código.
- Capa: 26 grupos, 6 líderes protegidos, 13 grupos reordenados, 31 miembros movidos, 7 listas cambiadas, ningún
  top 1 cambiado; todas son permutaciones. Las 10 señales salieron finitas para los 66 emparejados.
- Si la cobertura del test oculto se parece a la de este commit, el efecto del envío será menor que el proyectado.

Envío 59369484 (5-dic 01:06 UTC): **puntaje público 0.462**, frente a 0.520 del control propio (envío 59283869). Ver «Resultado en el tablero».

## Resultado en el tablero (5-dic, leído a las 14:04 UTC)

- Puntaje público 0.462 frente a 0.520 del control: −0.058, unos 7 primeros puestos completos de ~125 moléculas
  públicas. Es la mayor caída de las capas propias de ese día (FIX3 0.516, etapas 0.510, FIX3 + etapas sobre el
  0.522 0.509; el 0.522 tal cual reprodujo 0.522).
- La base no cambió: `output_v1/submission_pre_isolayer.csv` es byte a byte el `submission.csv` de la corrida
  propia del 0.520 (`submissions/v66ag_0520/outputs/base_copia_jarturo`, sha256 7583e0aa…). La caída viene de la
  capa.
- En las 400 listas del test visible (corrida G400 en Runpod) la capa cambió 390 listas y movió 7112 de 9539
  miembros, con un solo primer puesto cambiado: reescribe los puestos 2-25 por IR2L.
- Explicación más probable, sin demostrar: en listas reales muchas respuestas están en los puestos 2-25 y el orden
  del 0.520 ahí ya es bueno (ICE+GL); IR2L no lo mejora y lo reemplaza. El banco no lo vio aunque simulaba ICE+GL
  (listas fáciles, sin isómeros de PubChem, bases que no ordenan como el 0.520). No descartado: rasgos del motor en Kaggle distintos de los del banco, y
  cobertura del test oculto desconocida (23 % en el commit, 96 % en G400).
- Precedente: R10 y R10b, con listas reales de bases públicas, también predijeron ganancias que el tablero negó
  (HR +0.012 → −0.014; MIST-VOTE +0.018 → −0.012).
- Decisión: capa descartada tal como está; no volver a enviarla. Detalle en
  `experiments/sigbench_20261202/RESULTS.txt`, sección 12.

## Pasos que requieren aprobación explícita de Arturo (cada uno por separado)

1. ~~Crear el dataset privado~~ (hecho el 3-dic, versión 1).
2. ~~Kernels de humo en CPU~~ (hechos el 3-dic, `smoke_full` y `smoke_engine`, v1).
3. ~~Subir y ejecutar la variante~~ (aprobado el 3-dic; hecho el 5-dic a las 00:11 UTC, versión 1). La tarea
   programada para el 4-dic 19:07 se perdió porque la PC se reinició esa mañana; la subida se hizo en la sesión con
   `push_gpu.py` (todas las comprobaciones en PASS, recibo `kernel_push_gpu_v1_receipt.txt`).
4. ~~Enviar la salida de la versión 1~~ (aprobado el 5-dic ~00:10 UTC; enviado a las 01:06 UTC con `submit_gpu.py`,
   todas las comprobaciones en PASS: envío 59369484, `submission_ledger.json`, recibo `submission_gpu_v1_receipt.txt`). Puntaje público 0.462 (−0.058 frente al control).

Nota: `tools\kg.ps1` llama a `.venv\Scripts\kaggle.exe`, que no existe en esta laptop. El 3-dic se usó la CLI
`kaggle` del PATH (2.2.4) con los comandos equivalentes, por ejemplo `kaggle kernels push -p submissions\isolayer_0520\kernel`.

Riesgos conocidos: costo en la clase 1 (≈16 % del test) y duración. Si el 0.520 deja menos de 20 min, la celda no
corre y el envío equivale al 0.520. Ante cualquier fallo, `submission.csv` queda como lo dejó ICE+GL. Con la cobertura
real del pool (Enmienda 20, modelo M2) el banco espera, en la mezcla de clases de P, +0,0005 si el 0.520 se comporta
como la base A y +0,020 si se comporta como la B; no hay daño en ninguno de los dos casos.
