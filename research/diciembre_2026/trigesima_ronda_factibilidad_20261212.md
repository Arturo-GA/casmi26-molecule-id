# Ronda 30 — ¿Se puede correr ICEBERG 2.1 de verdad? Factibilidad medida

Fecha: 2026-12-12. Leí el `README.md` y el `pyproject.toml` del repo oficial
(`coleygroup/ms-pred`, espejo `samgoldman97/ms-pred`) por `raw.githubusercontent.com`, que sí
está permitido desde este contenedor. No descargué pesos ni instalé nada.

## 1. Corrección a la ronda 29: hay tres juegos de pesos, no dos

El `README` lo dice en una sola línea (sección de pesos preentrenados):

| Pesos | Entrenamiento | ¿Podemos usarlos? |
|---|---|---|
| ICEBERG 2.1 oficial | **NIST'23** | **No.** Se piden por correo con prueba de licencia de NIST |
| ICEBERG 2.0 (rama `iceberg_2.0`) | NIST'20 | **No** |
| ICEBERG y GLACIER *open-source* | **MassSpecGym** | **Sí**, MIT |

El aviso de la ronda 29 se confirma y se amplía: el repo ofrece explícitamente un correo
(`coleyms@mit.edu`) para pedir los pesos de NIST adjuntando la prueba de compra. Ese camino
está cerrado para nosotros por reglas, no por falta de licencia.

Los pesos abiertos están en Dropbox (dos carpetas, ICEBERG y GLACIER) y espejados en Zenodo
24285358. El espejo `tmach22/ms-pred` da la cifra que más nos importa de esos pesos abiertos:
**46 % de acierto en primer puesto recuperando entre candidatas de la misma fórmula**, y 57.8 %
de similitud de coseno. Es el número correcto para comparar, no el 40 % de titular, que es del
modelo NIST.

## 2. Inferencia: cabe en nuestra máquina

- **CPU sola es viable**: basta `cuda_devices: None`.
- En GPU, probado con `batch_size: 8, num_workers: 6` en una RTX 4070M de 8 GB. Nuestra RTX
  5070 Ti de 16 GB sobra.
- La demo del repo tarda **menos de 2 minutos** en una GPU de escritorio normal.
- ICEBERG 2.1 trae un **speedup de ~3×** sobre 2.0.
- Entrenar necesitaría 2 GPUs de 24 GB. **No necesitamos entrenar**, solo inferir.
- El repo ya trae el arnés de evaluación que queremos:
  `run_scripts/iceberg/06_run_retrieval.py`,
  `src/ms_pred/retrieval/retrieval_benchmark_torchmetrics.py` y
  `src/ms_pred/retrieval/bootstrap_metrics.py`, que da los intervalos de confianza por bootstrap.
  No hay que escribir la métrica a mano.

## 3. Dos riesgos reales de instalación

**RDKit pinchado a 2025.03.** El `pyproject.toml` fija `rdkit==2025.03.*`. Nuestro entorno y el
scorer de Kaggle usan **2026.03.3**. Si ms-pred se instala en el mismo intérprete, baja RDKit y
eso puede cambiar canonicalización, tautómeros e InChIKey14 de la submission. **Regla: ICEBERG se
corre en su propio entorno y solo se pasan puntajes; nunca se le deja canonicalizar un SMILES
que vaya al CSV.**

**DGL y la versión de Python.** Las extras piden `torch==2.6.0` más `dgl`, `torch-scatter`,
`torch-sparse` y `torch-geometric`, desde índices propios (`pytorch-cpu`, `pyg-cpu`, `dgl-cpu`),
y `pygmtools` desde un repositorio git. DGL no publica en PyPI y sus ruedas van atadas a la
versión exacta de torch. Kaggle corre **CPython 3.13**; dudo mucho que exista rueda de DGL para
cp313. Si no existe, **ICEBERG 2.1 no se puede instalar dentro del notebook de Kaggle**.

## 4. Por eso la vía correcta es precomputar, no instalar en Kaggle

Y aquí hay una cosa que el riesgo anterior vuelve irrelevante: **el `test.parquet` de esta
competencia es visible** (1213 filas, 400 moléculas). No hay un test privado oculto distinto; el
reparto público/privado es un reparto de esas mismas 400. Y el equipo ya hizo exactamente esto
antes: `exp19` precomputó ICEBERG a tres energías para **22 697 estructuras** en local.

Entonces:

1. Generar las candidatas en local, como ya se hace.
2. Puntuarlas con los pesos MassSpecGym de ICEBERG 2.1 en la RTX 5070 Ti, en su propio entorno
   con RDKit 2025.03.
3. Subir una tabla `(molecule_id, smiles, puntaje)` como dataset privado.
4. El notebook solo lee la tabla. Cero dependencias nuevas dentro de Kaggle, cero riesgo de
   cambiar RDKit en la ruta de la submission.

Eso convierte el cambio en lo mismo que ya está probado para el canal `ice` de `cell_09` y
`cell_12`: un fichero más, no un pipeline nuevo.

## 5. El orden de los pasos, y dónde se corta

1. **Comprobar primero qué pesos usa el stack hoy** (sha256 y procedencia). Si ya son
   MassSpecGym de la 2.1, todo esto no aporta nada y se cierra aquí.
2. **Comparación local en las 190 consultas de `exp57`** (productos naturales con isómeros de
   igual fórmula), con el resto congelado. Referencia: 114 primeros puestos. Umbral que propongo:
   **≥124 de 190** con IC95 pareado que no cruce cero.
3. Si pasa, precomputar la tabla para las 400 consultas del test y medir en los paneles 294/357.
4. Si pasa también ahí, va en **B**, no en A. A se queda en 0.532 intacto.

## 6. Lo que no sé

- **No sé si existe rueda de DGL para cp313.** No lo probé: desde aquí no puedo instalar y no
  quiero afirmarlo sin verlo. Si la vía de precomputar se adopta, deja de importar.
- **No sé el coste de inferencia por candidata** de la 2.1 con estos pesos. El dato de `exp19`
  (22 697 estructuras a tres energías en local) da el orden de magnitud de la versión vieja.
- **El 46 % de MassSpecGym no es nuestro dominio.** MassSpecGym es química general; nuestro test
  son productos naturales en un timsTOF Bruker. El 114 de 190 de `exp57` es la referencia real.
- El `README` advierte que las distintas estrategias (`msg_all`, `msg_known_ce`,
  `msg_simulation`) **seleccionan cohortes de evaluación distintas y sus puntajes no son
  directamente comparables entre sí**. Al elegir checkpoint hay que fijar uno y no mezclar cifras.
- MassSpecGym 1.5 está en Hugging Face; ese dominio no está permitido desde este contenedor. Solo
  haría falta si se quisiera reentrenar, que no es el caso.

Fuentes:
- [ms-pred, README e instalación](https://github.com/samgoldman97/ms-pred)
- [ms-pred, pesos abiertos entrenados con MassSpecGym (espejo)](https://github.com/tmach22/ms-pred)
- [ms-pred public models — ICEBERG 2.1 release, Zenodo 24285358](https://zenodo.org/records/24285358)
