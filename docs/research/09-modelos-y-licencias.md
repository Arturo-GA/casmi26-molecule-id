# 09 · Qué de la literatura sobre NIST se puede usar

La lista completa de datos, pesos y herramientas con su elegibilidad está en
[`../RESOURCES.md`](../RESOURCES.md), y las respuestas del host en
[`../FORUM.md`](../FORUM.md) §5. Esta página responde una sola pregunta: de cada trabajo
hecho sobre las librerías de NIST, qué es **idea** (se puede copiar) y qué es
**artefacto** (pesos o datos que no se pueden tocar).

La regla del host, en una línea: cualquier solución que use NIST o un modelo entrenado
con NIST queda descalificada, porque la licencia de NIST prohíbe redistribuir la
librería y sus derivados, incluidos pesos de modelos. Lo mismo para METLIN y las
librerías de los fabricantes. No es asesoría legal; es el estado del foro al 4-oct-2026.

## 1. Trabajos que solo usaron NIST para medir: todo aprovechable

En estos, NIST fue el banco de pruebas. El método, el código y los parámetros no
llevan nada de NIST dentro.

| Trabajo | Qué midió sobre NIST | Qué se aprovecha |
|---|---|---|
| Búsqueda híbrida (Cooper et al. 2019) | NIST 17, análisis con el compuesto excluido | el algoritmo entero; hay que reimplementarlo ([04](04-busqueda-y-analogos.md)) |
| "Beyond the Top Hit" (ASMS 2020) | listas de la búsqueda híbrida | subestructura común con umbral y ΔM |
| Entropía espectral (Li et al. 2021) | 434 287 espectros de NIST20 | la similitud y su regla de pesos; código abierto (`ms_entropy`) |
| Pesos de Enveda (Engler Hart et al. 2024) | consultas de GNPS contra NIST23 | la fórmula; la tabla de frecuencias de m/z se calculó sobre GNPS, que es abierto |
| Denoising Search (Kong et al. 2025) | umbral de ruido electrónico sacado de 230 000 espectros de NIST23 | las dos reglas de limpieza; código abierto |
| MS2Analyzer (Ma et al. 2014) | 19 329 espectros de NIST11 | la lista de 147 pérdidas neutras y sus especificidades |
| Siete Reglas de Oro (Kind & Fiehn 2007) | NIST02 como caso de prueba | las reglas y sus tablas ([05](05-masa-aductos-formula.md)) |
| Control de calidad entre librerías (Wallace et al. 2017) | librería EI de NIST | la lista de errores y la regla de las tres entradas |
| Guía de usuario de NIST 20 | — | tolerancias y opciones por defecto ([03](03-preprocesamiento-espectros.md)) |
| DreaMS, modelo de embeddings | NIST20 solo para evaluar | ver §3 |

El software de NIST (MS Search 2.4, MSPepSearch, MS Interpreter) es de descarga
gratuita y trae la búsqueda híbrida, pero es de Windows y no sirve dentro de un
notebook de Kaggle. La vía es reimplementar.

## 2. Trabajos entrenados con NIST: solo la idea

| Trabajo | Entrenado con | Idea que se puede copiar | Artefacto |
|---|---|---|---|
| GrAFF-MS (Enveda, Murphy et al. 2023) | NIST-20 | vocabulario fijo de 10 000 fórmulas de producto y de pérdida; espectro como distribución sobre fórmulas | pesos: no |
| ICEBERG y GLACIER, checkpoints "NIST" | NIST'20 / NIST'23 | — | pesos: no (además solo se entregan con prueba de licencia) |
| ICEBERG y GLACIER, checkpoints "MassSpecGym" | MassSpecGym | — | **pesos: sí** (host, hilos 742991 y 744338) |
| Atlas ICEBERG de PubChem (91 M de espectros predichos) | salida de un modelo NIST'23 | precalcular espectros del pool | datos: sin respuesta del host; no usar |
| 3DMolMS | NIST20 Q-TOF + librería de Agilent | filtros de calidad; conversión de energía | pesos: no |
| MassFormer, FraGNNet, SCARF, ICEBERG original | la literatura los entrena o evalúa sobre NIST'20 | arquitecturas (`../PAPERS.md` §5) | por defecto, no; comprobar el checkpoint |
| NEIMS | NIST 17 (EI) | — | irrelevante: es ionización electrónica |
| FIORA por defecto | NIST'17 | — | pesos: no. FIORA-OS, entrenado solo con MSnLib, sí (`../RESOURCES.md`) |
| SIRIUS / CSI:FingerID | el análisis de CASMI 2016 lo sitúa entre los métodos entrenados con librerías que incluyen METLIN y NIST | árboles de fragmentación; huella como intermediario | no: además es un servicio en línea |
| DreaMS, modelos ajustados para otras tareas (propiedades moleculares) | particiones MoNA + **NIST20** | — | tratar como prohibido |

## 3. El caso DreaMS

El hilo 745604 pregunta por DreaMS y sigue sin respuesta. Leyendo el paper:

- el preentrenamiento auto-supervisado usa GeMS, espectros sin anotar de GNPS;
- el modelo de embeddings para similitud se ajustó de forma contrastiva con un
  subconjunto de ~25 000 espectros de MoNA, y NIST20 se usó para **evaluarlo**;
- pero las particiones MoNA + NIST20 (439 927 espectros de entrenamiento) se usaron
  para **ajustar** el modelo en otras tareas, como la predicción de complejidad
  molecular.

Son checkpoints distintos. `../RESOURCES.md` lo resume como "afinado con MoNA; evaluado
en NIST20", que es cierto para el de embeddings y no para todos. Si el host lo aprueba,
usar solo el modelo de embeddings y anotar qué fichero se descargó.

## 4. La excepción: CFM-ID 4

Sus modelos de fábrica se entrenaron con METLIN, que el host mandó evitar, y aun así
lo aprobó expresamente (hilo 743774): publicado por un laboratorio importante en una
revista importante, se asume que los autores podían distribuir los pesos. Es una
excepción declarada, no un criterio que se pueda extender a otros modelos.

## Reglas

- **L1.** De un trabajo sobre NIST se copia el método, nunca los pesos ni los datos.
- **L2.** En `ms-pred`, solo los checkpoints etiquetados MassSpecGym.
- **L3.** DreaMS: solo el modelo de embeddings, y solo cuando el host responda.
- **L4.** Por cada modelo externo, anotar en el repo el repositorio, el fichero exacto,
  sus datos de entrenamiento y el hilo que lo respalda.
