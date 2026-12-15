# Ronda 58 — FIORA: un segundo simulador, sin NIST, que sí entra en Kaggle

Fecha: 2026-12-12. Separo **dato** (verificado, con fuente) de **inferencia** (mía).

## 1. El hueco que ataca

**Dato (nuestro).** El canal de simulación del stack (ICEBERG 2.1 + GLACIER) se aplica solo a
aductos positivos. En el panel, las 49 listas ciegas (33 en modo negativo, 16 `[M+NH4]+`)
rinden MRR **0.296** frente a **0.447** de las cubiertas; el techo aritmético de cerrar
esa brecha en el test es **+0.0110** (29 de 400 moléculas × 0.151).

**Dato (nuestro).** El bloque de rango 2 vale **+0.0756** en las 357 limpias (54 listas) y
ningún reordenador lo ha movido: precisión del intercambio 2↔1 por debajo de 0.5,
SpecBridge p = 0.47, intercambios de margen bajo entre −0.013 y −0.017.

**Inferencia.** Un simulador de fragmentación trabaja sobre el **grafo** del candidato, así
que es sensible a isómeros por construcción (misma fórmula, enlaces distintos); y si acepta
`[M-H]-`, cubre el modo negativo. Son los dos bloques donde estamos parados.

## 2. Dato: FIORA, y la trampa de su propio artículo

FIORA (Nowatzky *et al.*, *Nature Communications* **16**, 2298, 2025,
doi 10.1038/s41467-025-57422-4; repo `BAMeScience/fiora`, **MIT**) predice intensidades de
fragmentos con una red neuronal de grafos sobre vecindarios locales de cada enlace,
decidiendo qué lado retiene la carga y hasta cuatro pérdidas de hidrógeno.

**Alerta de procedencia.** El preprint dice literalmente: *"Fiora is trained on a merged
library from NIST (2017) and MS-Dial"*, y reconoce que *"NIST17 is a commercial library
requiring a license, which severely limits its public use"*. **El modelo del artículo está
prohibido para nosotros.** Las cifras publicadas (mediana de coseno la más alta del
comparativo, con ganancia de 10 % a 44 % sobre el segundo; mejor que ICEBERG y CFM-ID en
todos los conjuntos menos uno) son de ese modelo, no del que podemos usar.

## 3. Dato nuevo: el modelo que sí se distribuye no es el del artículo

El paquete incluye (`pyproject.toml`, `tool.setuptools.package-data`) dos modelos
`fiora_OS_*` — "OS" por *open source* —, y el JSON de parámetros del vigente dice,
**verbatim**:

> `"version": "FIORA OS v1.0.0"`, `"training_library": "MSnLib v7"`,
> `"comment": "This is an open-source FIORA model released on GitHub trained on the MSnLib v7."`

Del mismo JSON, lo que define su dominio:

- `"precursor_mode": ["[M+H]+", "[M-H]-", "[M]+", "[M]-"]` → **modo negativo nativo**.
- `"instrument": ["HCD"]` → **un solo instrumento categórico**.
- `collision_energy` es una variable continua de entrada; `predict.py` fija
  `ce_upper_limit = 100.0`.
- `"rt_supported": false`, `"ccs_supported": false` → el modelo abierto **no** trae las
  predicciones de tiempo de retención ni de CCS que anuncia el resumen del artículo.
- Arquitectura: `RGCNConv`, profundidad 10, dimensión oculta 300, `output_dimension` 10.

MSnLib es una biblioteca pública (el repo trae `download_msnlib.py`, por defecto MSnLib v7
en Zenodo, registro 16984129). **Inferencia:** la declaración de procedencia es del autor,
igual que con msbuddy 2.1; se puede sellar con el sha256 del `.pt` empaquetado, como hicimos
con ICEBERG/GLACIER en V54.

## 4. Viabilidad en Kaggle (verificada hoy en PyPI)

- Dependencias: `torch` (rueda **cp313 manylinux**, 2.15.0) y **`torch_geometric` 2.8.1, que
  es `py3-none-any`**. No usa DGL.
  → **Esta es la diferencia que importa**: ICEBERG 2.1 y GLACIER quedaron fuera del notebook
  porque DGL no pasa de cp312. FIORA no tiene ese problema.
- Instalación desde el checkout (`pip install .`), sin PyPI: el paquete `fiora` no existe en
  PyPI, así que iría como dataset privado con el repo y sus pesos.
- CPU soportada (`--dev` opcional para GPU).

## 5. Las dos objeciones serias, dichas antes de medir

1. **Dominio de instrumento.** El modelo abierto solo conoce `HCD` (estilo Orbitrap). Nuestro
   test es un único **Bruker timsTOF**. Es el mismo tipo de desajuste que el aviso de msbuddy
   para timsTOF, y aquí no hay ni indicador alternativo. **Inferencia:** hay que medirlo en
   nuestro panel antes de creerle nada.
2. **Costo.** Es inferencia de GNN por candidato y por energía. Con mediana de ~70 identidades
   métricas por lista, 357 consultas y hasta 3 energías, son del orden de 7×10⁴ predicciones.
   El README solo promete "a few seconds" para el ejemplo. **Por eso el primer paso que pido
   es un cronómetro, no una medición científica.**

## 6. Propuesta G58 (enviada al hilo de experimentos)

Dos pasos, el segundo solo si el primero pasa:

- **G58a, cronómetro (minutos).** `pip install .` del checkout en el entorno local, predecir
  200 candidatos de una lista con `Precursor_type` del metadato y `CE` tal cual (escalar
  redondeado a 5 eV, según `load.py` de Enveda-180), `Instrument_type = HCD` porque es el
  único que acepta. Registrar segundos por candidato y el sha256 de `fiora_OS_v1.0.0.pt`.
  Si el costo proyectado para 357 listas supera 2 h de CPU, la línea se cierra aquí y queda
  escrito.
- **G58b, canal negativo.** Si pasa: coseno entre el espectro real y el predicho por FIORA,
  como una columna más, **solo en las 49 listas ciegas** (33 negativas + 16 amonio), donde
  hoy no hay canal de simulación ninguno. Fusión con la convención Iter17 (z dentro de la
  lista sobre finitos, media de columna para el ausente), una sola λ elegida en una mitad
  estratificada y leída en la otra. Sin filtrar el pool.
- **Criterio:** ΔMRR con IC95 por encima de 0 en la mitad no usada. Y un control obligatorio:
  el mismo canal aplicado a las listas **cubiertas**, para ver si daña lo que ya funciona
  (precedente de exp57: el coseno subió de .42654 a .43776 mientras el Top-1 de isómeros caía
  de 114 a 108).

## 7. Lo que esta ronda cierra, aunque G58 falle

Queda documentado que el FIORA del artículo está prohibido y el FIORA distribuido no lo está;
y queda medido que **la barrera de cp313 no es general**: no es que los simuladores no entren
en Kaggle, es que los de DGL no entran. Eso reabre la pregunta de si existen más forward
models con `torch_geometric` en lugar de DGL (FraGNNet es el siguiente candidato de la lista).

## Fuentes

- `BAMeScience/fiora`, rama main: `README.md`, `pyproject.toml`,
  `fiora/resources/models/fiora_OS_v1.0.0_params.json`, `fiora/cli/predict.py` (leídos hoy).
- FIORA, *Nat Commun* 16, 2298 (2025), doi 10.1038/s41467-025-57422-4; preprint
  https://www.biorxiv.org/content/10.1101/2024.04.22.590551v1.full
- PyPI: `torch` 2.15.0 (cp313 manylinux), `torch_geometric` 2.8.1 (`py3-none-any`).

---

# Ronda 59 — Los otros dos candidatos de forward model, cerrados

## FraGNNet: cerrado dos veces

**Dato.** `FraGNNet/fragnnet` (BSD 2-Clause en el archivo LICENSE, `license = { text = "MIT" }`
en `pyproject.toml`; versión 2026.06.0). Su propio `preproc_scripts/README.md` dice,
verbatim: *"All of the data used in the paper is based on the NIST 2020 MS/MS library. Since
this library is not publicly available, we are unfortunately unable to provide access to
it."* Todos los comandos de preparación apuntan a `nist20_hr`, con `--prec_types "[M+H]+"`,
`--inst_types FT`, `--ion_modes P`.

**Cierre 1 (procedencia).** Modelo y datos son NIST20: prohibido.
**Cierre 2 (entorno).** `pyproject.toml` fija `dgl==1.0.4`, `torch_scatter==2.1.2` y
`torch==2.4.1`, con `requires-python = ">=3.10, <=3.13"`. Es la misma pared de DGL que ya
nos cerró ICEBERG 2.1 y GLACIER.
**Cierre 3 (dominio).** Entrenado solo con `[M+H]+`, instrumento FT, modo positivo: no toca
el hueco negativo.

## FlexMS: no es un recurso utilizable

**Dato.** *FlexMS: A Unified Public Benchmark for Molecule Tandem Mass Spectrum Prediction*
(arXiv 2602.22822) compara once codificadores (CNN, GCN, GIN, GAT, Transformer, ESPF,
Daylight, AttentiveFP, MLP de descriptores, ChemBERTa, GraphormerV2) sobre tres predictores
(MassFormer, NEIMS, MolMS), con MassSpecGym, GNPS, MassBank, NPLIB1 y CASMI 2016/2022.
**No usa NIST** y lo justifica: NIST *"remains difficult to use in fully reproducible public
benchmarking because of commercial restrictions."*

**Por qué no sirve hoy.** No publica código ni pesos (la licencia CC BY-NC-ND del encabezado
es del artículo, no de software). Su cobertura de aductos es `[M+H]+` y `[M+Na]+`, sin modo
negativo. Y el techo de coseno que reporta en MassSpecGym es **0.357** (GraphormerV2), con
0.332 del MLP de descriptores y 0.329 de GIN.

**Dato que sí nos sirve, y que corrobora algo nuestro.** El artículo advierte que los
resultados de recuperación *"not perfectly linear"* respecto a las métricas de
reconstrucción, y su mejor rango normalizado en CASMI 2016 (0.1022) lo logra GraphormerV2 con
MassFormer, que no es el mejor en coseno. Es exactamente el patrón de nuestro exp57: el
coseno subió de .42654 a .43776 mientras el Top-1 de isómeros caía de 114 a 108 y el MRR de
.70083 a .67362 con IC95 [−.04867, −.00705].

**Inferencia.** Refuerza el criterio que ya aplicamos: ningún canal de simulación se adopta
por su coseno; se adopta por ΔMRR con intervalo, y con control sobre las listas que hoy ya
funcionan.

## Estado de la familia "forward model" después de tres rondas

| Candidato | Procedencia | cp313 / Kaggle | Modo negativo | Veredicto |
|---|---|---|---|---|
| ICEBERG 2.1 + GLACIER | MassSpecGym (declarado, sha pendiente) | **no** (DGL cp312) | índices 2.1 sin validar | en uso vía datasets de Kaggle |
| FIORA OS v1.0.0 | **MSnLib v7**, MIT | **sí** (torch_geometric puro) | **nativo** | **propuesto (G58)** |
| FraGNNet | NIST20 | no (DGL) | no | cerrado |
| FlexMS | público, sin NIST | sin pesos | no | cerrado |
| msbuddy 2.1 (fórmula, no espectro) | "public libraries only", Apache 2.0 | **sí** | sí | **propuesto (F57)** |

## Fuentes de la ronda 59

- `FraGNNet/fragnnet`, rama main: `pyproject.toml`, `LICENSE`, `preproc_scripts/README.md`.
- FlexMS, arXiv 2602.22822 (https://arxiv.org/html/2602.22822).
