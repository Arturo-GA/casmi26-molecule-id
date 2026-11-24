# Activos, restricciones y recursos sin explotar (24-nov-2026, ~16:30 UTC = 11:30 Perú)

Leyenda: **[M]** medido (archivo del proyecto o comando de solo lectura de hoy), **[I]** interpretación mía, **[NV]** no verificado. "SIN EXPLOTAR" marca lo que ni la base 0.509 ni nuestras capas usan. Censos de hoy en `C:/Users/Arturo/AppData/Local/Temp/claude/eb800354dc7f5661/bdeb9e28-9b75-4666-9d53-2a188cb062a0/scratchpad/w1/assets/` (`train_census.json`, `np_share_by_source.json`).

## 0. Lo esencial

1. **La segunda T4 está ociosa durante casi toda la corrida oculta de la base 0.509** [M, por código]. El notebook no menciona `cuda:1`, `CUDA_VISIBLE_DEVICES`, `device_count` ni `DataParallel`; revisé también sus 6 blobs base64 decodificados y el pipeline 0.465 congelado. Todo usa `'cuda'` por defecto. Heliosli (0.508, pesos privados) ya corre FRIGID+E1 en la GPU 1 en segundo plano (`research/external/heliosli_cells/cell_11.py`); nuestra celda GEN corre en serie al final. [I] Son varias horas de T4 por corrida que no alargan la cadena.
2. **MIST-M (afinado completo) no está en Kaggle** [M]: `kaggle datasets list --mine --search mist` solo devuelve `jarturo/casmi26-mist-ft`, y `datasets/casmi26-mist-ft-m/` (289 MB) solo existe en local. En timsTOF duplicaba los aciertos exactos de GEN (13 % frente a 5,5–6,8 %).
3. **Casi no hay productos naturales medidos en timsTOF** [M]: 207 identidades con clave LOTUS tienen espectros timsTOF, y 203 de ellas son `enveda-np-examples`; enveda-180 tiene 4. El conocimiento de productos naturales del train está en Orbitrap/QTOF: riken 7.647 identidades LOTUS, gnps 7.575, mona 5.684, msdial 4.863, pluskal 4.229, massbank 3.247.
4. **Tiempo** [I sobre M]: base 0.509 ≈ 6 h ocultas, ≈ 6,2–6,8 h con GEN. Quedan ≈ 2 h antes de que las guardias de la propia base (8,55–8,75 h) empiecen a saltarse capas.
5. **Presupuestos** [M]: RunPod 131,41 USD libres de 150; Kaggle GPU 14,84 h hasta el 28-nov 00:00 UTC; 3 envíos hoy y como mucho 103 hasta el 14-dic.

## 1. Inventario

### a) Datasets privados en Kaggle [M: `datasets list --mine`, metadata local]

| Dataset | Contenido | Tamaño | Estado |
|---|---|---|---|
| `jarturo/casmi26-mist-ft` | `mist_ft.pt` = M050 (mezcla 0,5 de `mist_msg_aug` público y nuestro afinado timsTOF+MassSpecGym), código MIST (MIT), `mist_lite.py` | 268,6 MB | usado: MIST-VOTE (−0,012), GEN (58833337, pendiente) |
| `jarturo/casmi26-gen-insert` v2 | `gen_cell_body.py` 180 KB, `wheels313.tar` (95 paquetes), `frigid_src.tar`, `safes.tar` | 154,7 MB | usado por GEN; entorno offline de FRIGID reutilizable sin otra subida |
| `jarturo/casmi26-hr-exactmass` | `hr_a/hr_b.pt` (574 MB fp16 c/u) + copia de EPRIOR | 1,06 GB | restó entre −0,011 y −0,015 |
| `jarturo/casmi26-eprior` | 3 modelos de 3,3 MB | 9,2 MB | restó −0,013 |
| `casmi26-mist-ft-m` | `mist_ft_m.pt` (M) | **no existe en Kaggle** | **SIN EXPLOTAR** |
| `rdkit313`, `rdkit2025compat` | wheels RDKit cp313 | 36 MB c/u | infraestructura |

### b) Checkpoints y cachés locales de noviembre [M: tamaños]

| `experiments/…` | Binarios | Estado y qué habilitaría |
|---|---|---|
| `mist_ft_20261123` (2,4 GB) | `results/ckpt/mist_ft_{M025,M050,M075,M100,Z}.pt`, 289 MB c/u; `results/fp/*.npz`, huellas cacheadas de 5 variantes en los bancos A (R10), B (panel NP), C, E (2.000 enveda-180), H y R; `payload/mist_slim.parquet`, 656 MB (611.045 espectros featurizados) | **SIN EXPLOTAR**: M075, M100 y Z, y los ensambles de huellas. Permiten estudiar en CPU compuertas de GEN por acuerdo entre huellas con las salidas de FRIGID ya generadas |
| `ice_ft_own_20261123` (546 MB) | `results/run1/best_latest.ckpt` 40,6 MB (ICEBERG afinado con datos mixtos); `slim_full.parquet` 420 MB | cerrado: isómeros NP 16–19 % (el público 12 %), cola +0,007; no está en Kaggle. Valor bajo |
| `exactmass_prod_20261121` (5,5 GB) | 6 checkpoints HR de 574–594 MB; huellas empaquetadas de las 715.048 estructuras de train+pool: `union_fp4096h/n` 366 MB, `union_fpmulti` 1,24 GB, `union_fp1024n` 92 MB | HR agotado como votante. Los paquetes de huellas puntúan cualquier predictor contra el pool en segundos |
| `eprior_20261122` (121 MB) | `eprior*.pt` 3,3 MB; `bench_ll.parquet` 93 MB | agotado |
| `frigid_bench_20261123`, `gen_insert_20261123` | `results/gen_out_*.jsonl` (R10b 1.520 filas, timsTOF 956, escalas de 256 muestras); `kaggle/len_trees.npz` | sirven para reglas nuevas sin GPU |
| `col_signals_20261120` | `packall_mz/it.npy` 1,30 + 0,65 GB (los 2.539.608 espectros, con `ce_mean/ce_n`); `peaks.bin` 2,34 GB; `kit_c0_scaffold_holdout.pt` 11,9 MB | caché para entrenar y featurizar rápido; kit con hold-out por andamio para bancos honestos |

### c) Datos

**train.parquet** [M; leí 9 columnas en 9 s]:
- Tamaño: 2.539.608 espectros y 275.810 claves; 1.899.640 positivos y 639.968 negativos.
- Instrumentos: timsTOF 1.154.969 (enveda-180 1.153.785 + np-examples 1.184). Familia Orbitrap ≈ 0,95 M, QTOF ≈ 0,34 M, trampa/QqQ/otros ≈ 0,06 M y ≈ 0,035 M sin rótulo; la agrupación de ~90 rótulos es mía.
- Energía de colisión: desconocida en 337.443 (todo gnps y 92 % de spectraverse); 40 eV 388.446; 60 eV 324.801; 20 eV 291.644; escalonada 495.502.
- enveda-180 usa la rejilla 20/40/60 eV más una escalonada de 3 pasos. El 29 % de sus espectros son dímeros ([2M+Na]+ 188 k, [2M+H]+ 89 k), un aducto que el test no tiene.
- **`enveda-np-examples` (250 moléculas) usa otra adquisición**: 575 de sus 1.184 espectros quedan fuera de esa rejilla (35 y 80 eV, escalonadas de 2, 4 y 5 pasos). Sus aductos se parecen a los de la lista del test: NH4 8 %, formiato 9 %, Na 7 %. En el test visible, [M+H]+ es el 79 %.
- [I] Si el test oculto se adquirió como los np-examples, lo condicionado a la rejilla de enveda-180 queda fuera de distribución. El scorer público solo ve la media de la energía y cuantiza m/z a 0,12–0,49 Da (`col_signals_20261120/RESULTS.txt`).
- Test oculto (`research/nist_update/COMPETITION.md`): ~1.500 espectros de ~400 moléculas, **todos timsTOF** (no hay Orbitrap, contra lo que supone el encargo), masas de 157 a 1.159 Da, clases estimadas 16/45/39.

**Recursos externos y locales** (uso por la base 0.509 [M]: grep del notebook y del pipeline congelado decodificado)

| Activo | ¿Lo usa la 0.509? | Nota |
|---|---|---|
| `research/external/pubchem_popularity_prior`: en local `pc_ik14` 1,48 GB, `pc_lsid/lpmid/src_mask`, `pool_popularity.csv` | sí (`pc_*`, pubchemlite, growth/delta) | **SIN EXPLOTAR**: `pc_lpatent` y las huellas de 10.226 bits de 106 M estructuras (69 GB, solo en Kaggle; evitan RDKit) |
| `data/external/pubchem_membership_20261116` (copia de `pc_ik14`; también montado en Kaggle) | — | **SIN EXPLOTAR** como compuerta de GEN: si la estructura generada está en PubChem, es una clase 2 que la base no recuperó; si no está, candidata a clase 3 |
| `np_knowledge_table` (en local solo `lotus_structure_genus`: 293.503 pares, 150.201 estructuras, 8.240 géneros) | sí: `natural_products.parquet`, `np_pathway` y 751 espectros de `external_reference_spectra` | Sin usar: `sugar_and_acyl_units` (su autor no vio ganancia), `spectra_chemistry`, `descriptors`. La taxonomía ya está programada en la celda VT (`TAX`, con `W_TF=0`) y su autor midió 0,000 en el grupo débil: prioridad baja |
| `extlib_gnps_full` (198.581 filas) | sí, sin las 117 filas NIST | — |
| `timstof_iceberg` (hjyact) | no | FM-TAIL restó −0,003 |
| `np_panel_benchmark`, `fold_safe_fpnet_meta` | sí | contaminados como banco de productos naturales |
| `data/external/massbank202611_census` (250 MB) | no | solo 112 claves (1.494 registros) fuera de train y de las bibliotecas, casi todas de Eawag: bajo valor (medido el 17-nov) |
| Isótopos del precursor dentro del MS2 (M+2 transmitido ~41 %, M+1 ruidoso con r = 0,43; `col_signals`) | no: en el código, "isotop" solo aparece como "monoisotopic" | **SIN EXPLOTAR**: comprobar Cl/Br/S en la fórmula del líder, que es la entrada de GEN (correcta en 76–80 % de las listas sin respuesta) |
| Productos naturales de Orbitrap/QTOF del train (~26 k identidades COCONUT) | indirecto | parcial: MIST-FT usó timsTOF del train + MassSpecGym, no riken, msdial ni pluskal del train (solape con MassSpecGym [NV]); ICE-FT sí los usó |
| R10b (de Codex, solo lectura): 1.312 consultas Orbitrap con listas finales e intermedias de la base 0.501 y etiquetas (222 NP) | — | el único banco con listas reales; no es timsTOF ni la base 0.509 |

### d) Tiempo de ejecución

| Pieza | Valor | Fuente |
|---|---|---|
| Familia 0.501/0.505 (control 0,505 + 5 variantes), del envío a COMPLETE | 5 h 22 m – 5 h 46 m (n = 6, sondeo cada 5–10 min, incluye la cola si la hubo) | `kaggle_out/submission_watch{,3}.log`, `submit_ledger.json`, STATUS [M] |
| Familia 0.495 | 5 h 05 m – 5 h 23 m (n = 3); con EPRIOR, 6 h 01 – 6 h 11 | ídem [M] |
| 0.509 según su autor | "about 6 hours"; commit de unos 25 min | celda 0 del notebook |
| Capa VT | tope de 6.000 s; 6,4 s/molécula en el commit; actúa en 130/400 del test visible → ~15 min | log v2 [M], estimación [I] |
| GEN con 2 T4 | carga de FRIGID 217 s por worker; 11,9 s por molécula (mediana); proyección 39,7 min/400; el grupo restpos fue 270/400 en el visible → ~30–35 min | `after_push_validate_gen.log`, `gen_worker_a_0.log` [M] |
| Commit smoke 0.509+GEN | 2.497 s (v1), 2.606 s (v2), tras 3,6 h de cola | STATUS [M] |
| Guardias de la base | VT se salta si quedan menos de 600 s bajo 8,75 h − 900 s; P5 8,6 h; APRIOR/UNIQ/NPX/E180X 8,7 h; GEN 8,25 h | código [M] |

[I] Total oculto de 0.509+GEN: ≈ 6,2–6,8 h; holgura en serie ≈ 2 h, y un timeout pierde el envío. La primera medida directa llegará con 58833337 (enviado a las 13:58:08 UTC; el vigía escribe en `submission_watch4.log`). Los logs de la corrida oculta no se ven: solo se mide el total. Conviene precalcular en RunPod todo lo que no depende del test (huellas, bibliotecas generadas) y montarlo como dataset.

### e) Presupuestos [M]

- **RunPod**: gastados 18,59 de 150 USD (`tools/runpod/GASTOS.md`, 24-nov 03:30 UTC, sin pods vivos) → **131,41 USD** libres.
  - Tarifas vistas (Community/Secure): A5000 0,16/0,27; 3090 0,22/0,50; 4090 0,34/0,89 USD/h. La L40S de Codex sale a ≈ 1,15 USD/h.
  - Codex tiene su propio presupuesto: 16,67 de 30 USD.
- **Kaggle GPU**: 15,16 h usadas y **14,84 h libres**; se renueva el 28-nov 00:00 UTC (27-nov 19:00 Perú) con 30 h por semana. Un commit de la 0.509 ≈ 0,72 h, es decir unos 20 commits esta semana [NV: si 2 T4 cuentan doble, unos 10]. TPU: 20 h sin uso.
- **Envíos**: hoy 2 usados y **3 libres**; el cupo se reinicia a las 00:00 UTC (19:00 Perú). Del 25-nov al 14-dic: 20 días × 5 = 100, así que como mucho 103.
  - Hay que elegir 2 envíos finales; el 7-dic vence el plazo de reglas y fusión de equipos.
  - [I] Con ~7 h de latencia y la regla de esperar los puntajes decisivos, salen 2–3 lecturas útiles por día.
- **Local**: 52 GB de disco libres; RTX 5070 Ti ociosa (solo si Arturo lo pide).

### f) Herramientas que abaratan experimentos

- **`submissions/hr_exactmass_0495/build.py`**:
  - Bases: `ishan_0509` (vigente), `pablo_0506`, `ozertuu_0510`, `kozykappa_0501`, `taeyangg4_0495`. Las bases "planas" se copian sin cambios y las celdas propias se añaden al final.
  - Filtro NIST activado por defecto.
  - Sondas: `--truncate K`, `--doclead*`, `--ice*`, `--mist*` y `--gen*` (`--gen-samples`, `--gen-promote`, `--gen-max-heavy`, `--gen-margin`, `--gen-stratum restpos`, `--gen-in-dataset`, `--gen-deadline-h`).
  - Escribe `BUILD.json` con los sha256.
- **Celda GEN**: `gen_cell.py` + `gen/gen_worker.py` (un proceso por GPU, paquetes propios en /tmp, hora límite; un fallo deja el CSV intacto); `gen_loader_cell.py` (cargador de 2 KB verificado por sha256); `gen/fetch_frigid_env.py`.
- **Validación**: `gen/validate_gen_probe.py` (CSV válido, celda aplicada, entrada idéntica al control, réplica de la regla, proyección de tiempo); `after_push_validate_gen.sh` espera el commit, baja salidas, valida y anota en STATUS; `fetch_probe.py`, `compare_runs.py`.
- **`submit_once.py`**: revisa cupo y estado, crea el candado y anota en el ledger; con `--api` guarda el cuerpo de un HTTP 400.
- **RunPod (`tools/runpod/`)**:
  - `pod.ps1` exige `-MaxHourly` y sin `-Yes` solo ensaya; `transport.ps1`; `deadman.sh` (apagado propio, verificado); `end_when_done.sh`.
  - La receta `experiments/gen_insert_20261123/pod/kg_env.sh` está **desfasada**: instala torch 2.10.0+cu128 y la imagen real de Kaggle trae 2.11.0+cu130 (`gen_worker_a_0.log`).
- **Lectores de R10b**: `experiments/mist_ft_20261123/score_r10b.py`, `r10b_protect.py`, `experiments/gen_insert_20261123/score.py`, `weak_group_r10b.py`, `check_cell_*.py`; y `tools/run_experiment.py`.
- **Reproducción de Codex** (`experiments/codex_runpod_0501`): la base 0.501 completa en una L40S a 10,65 s y 0,0034 USD por consulta; daría listas reales para paneles nuevos.

## 2. Restricciones duras

1. **Tiempo**: 9 h por corrida, sin internet; la base ya consume ~6 h.
2. **Tamaño del notebook**: la fuente no puede pasar de 1 MiB. La 0.509 pesa 1.037.754 bytes y nuestra v2 1.041.432, así que quedan ~7 KB. Todo código nuevo va en un dataset privado con un cargador verificado por sha256.
3. **Datasets con versiones**: un dataset ajeno sin versiones bloqueó el envío (HTTP 400, FAILED_PRECONDITION) y eso solo se descubre al enviar. La solución es copiar el contenido público a un dataset propio.
4. **NIST**: el organizador lo prohíbe (discusión 750330). La 0.509 ya quita las 117 filas. Arturo acepta el riesgo en las sondas; hay que mantener una variante conforme. El MIST público se entrenó con MassSpecGym y simulados, sin NIST según su procedencia.
5. **Licencias**: se permiten datos "públicos y gratuitos". NPAtlas es CC BY-NC; los archivos de ishankarnick y las semillas de prvsiyan, CC BY-NC-SA; el código de MIST y FRIGID, MIT. La licencia del checkpoint de FRIGID (Zenodo 23543494) no está verificada [NV].
6. **GPU por lotes**: como mucho 2 sesiones entre cola y ejecución; la cola va de minutos a más de 3,6 h; no se puede cancelar por CLI.
7. **Subidas**: desde esta PC van a ~0,27 MB/s (289 MB ≈ 18–20 min), y `datasets version` vuelve a subir todo, así que conviene un dataset pequeño por modelo.
8. **Pesos de terceros y GPU local**: los checkpoints de terceros solo se cargan en pods; la GPU local solo a pedido.
9. **El commit no mide el efecto**: ejecuta 12 moléculas visibles, que son filas de enveda-180; valida la mecánica, no el efecto.
10. **Resolución del tablero**: el público tiene ≈ 125–130 moléculas; un acierto en el puesto 1 vale ≈ 0,008 y en el puesto 2, ≈ 0,004.
11. **Dependencias externas**: el kernel `popwenman/casmi26-scorer-train-v80`, los 15 datasets públicos de la base y `kvswim/frigidckpts-casmi26` pueden dejar de poder montarse; según prvsiyan, el kernel de bgunshui dejó de poder adjuntarse el 4-nov. Es un riesgo para envíos nuevos, no para los ya puntuados [I].
12. **Hardware de Kaggle**: la RAM y la CPU de la máquina T4×2 no figuran en nuestros logs [NV].

## 3. Camino más barato para probar una señal nueva

| Paso | Qué | Duración realista | Coste |
|---|---|---|---|
| 1 | Protocolo previo y réplica offline en CPU sobre R10b (exigir IC95 sobre cero en el estrato NP de 222), sobre salidas de FRIGID ya generadas o sobre huellas cacheadas | 1–3 h | 0 |
| 1b | Solo si hace falta inferencia nueva: pod A5000/3090/4090 con `deadman.sh`, ensayando la celda con `kg_env.sh` corregido a torch 2.11/cu130 | 1–5 h | 1–5 USD |
| 2 | Código a un dataset privado pequeño (minutos si pesa menos de 10 MB; ~20 min si son 289 MB); `build.py --base ishan_0509 --commit-mode smoke …`; comprobar que quede por debajo de 1 MiB | 0,5 h | — |
| 3 | `kernel-push` con el visto bueno de Arturo → cola de 0–4 h + ~45 min; `after_push_validate_*.sh` valida solo | 1–5 h | ~0,72 h de GPU |
| 4 | `submit_once.py` → corrida oculta | 6,2–7 h | 1 envío |
| 5 | Comparar contra el 0,509 público (sin control propio, por la regla de Arturo) | — | — |

De la idea al puntaje: ~10–14 h en el mejor caso y ~1 día lo típico; con inferencia nueva, 1–1,5 días.

[I] Atajo para el tiempo de ejecución: lanzar la celda nueva al inicio como proceso en segundo plano en la GPU 1 (el patrón de heliosli) en vez de añadirla en serie; así no gasta holgura. El límite es que la fórmula del líder solo es definitiva al final. Heliosli espera a que el pipeline congelado exporte sus listas, que en el commit llegó a los ~20 min de 43.

## 4. Lo que no pude verificar

- Duración oculta de 0.509+GEN (58833337 pendiente); reparto por etapas y uso real de GPU 0/CPU en esas ~6 h.
- Si el cupo cuenta doble con 2 T4; RAM y CPU de Kaggle.
- Si el test oculto sigue la adquisición de np-examples o la de enveda-180.
- Puntajes de los notebooks públicos con FRIGID (`research/external/frigid_public_20261124`).
- Licencia del checkpoint de FRIGID; solape entre MassSpecGym y las bibliotecas del train.
