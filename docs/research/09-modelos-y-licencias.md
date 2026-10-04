# 09 · Qué modelos y bases se pueden usar

La regla del host tiene dos partes (hilos [741359], [742193]):

1. Todo dato externo debe ser público y accesible para todos sin costo.
2. Un modelo de pesos abiertos vale solo si su distribución respeta la licencia de los
   datos con que se entrenó. Publicar bajo MIT unos pesos entrenados con una librería
   que prohíbe redistribuir derivados sigue siendo una infracción.

NIST es el ejemplo que el host da de lo segundo: "cualquier solución que use NIST o
esté entrenada con NIST será descalificada" ([744470]).

Esto no es asesoría legal; es el estado de las respuestas del host al 4-oct-2026.
Ante la duda, preguntar en el foro antes de construir encima.

## Datos y bases de estructuras

| Recurso | Estado | Fuente |
|---|---|---|
| `train.parquet` y cualquier modelo entrenado con él | permitido | host, [742265] |
| `enveda-np-examples` | permitido (considerarlo abierto) | host, [742193] |
| Enveda-180, release de Zenodo (CC BY 4.0) | permitido | host, [743569] |
| MassSpecGym | permitido | host, [742991] |
| COCONUT | permitido | host, [741912] |
| PubChem (estructuras para recuperación) | permitido | host, [741857] |
| **NIST** 17 / 20 / 23 | **prohibido** | host, [744470] |
| METLIN | evitar | host, [742193] |
| Librerías distribuidas por los fabricantes (Thermo, Bruker, SCIEX) | evitar | host, [742193] |
| Versiones nuevas de GNPS, MassBank, MoNA (solo registros CC0 / CC BY) | sin respuesta | [745228] |
| ChEBI + LIPID MAPS empaquetados por prvsiyan (CC BY-NC-SA) | no comercial: dudoso para premio | notebook de Gluzdov |
| Datasets de Ahmed Berat Özer (pool, FPNet, ICEBERG, GLACIER empaquetados) | "Other (non-commercial)": sin respuesta | [745072] |

Dentro de GNPS hay sublibrerías derivadas de NIST (por ejemplo
`GNPS-NIST14-MATCHES`) y de HMDB ([745228]). Si se trae GNPS por fuera de
`train.parquet`, hay que filtrarlas.

## Modelos

| Modelo | Entrenado con | Estado |
|---|---|---|
| ICEBERG 2.1, pesos "MassSpecGym" (`coleygroup/ms-pred`, MIT) | MassSpecGym | permitido ([742991], [744338]) |
| GLACIER, pesos "MassSpecGym" | MassSpecGym | permitido ([744338]) |
| ICEBERG / GLACIER, pesos NIST'20 o NIST'23 | NIST | **prohibido**; además solo se entregan con prueba de licencia NIST |
| Atlas ICEBERG de espectros predichos para 91 M de estructuras de PubChem | salida de un modelo entrenado con NIST'23 | sin respuesta ([745134]); no usar hasta que la haya |
| Codificadores MIST publicados con FRIGID | MassSpecGym | permitido según el criterio de [742991] |
| CFM-ID 4.0 (modelos de fábrica) | METLIN | **permitido expresamente** ([743774]) |
| Espectros simulados con CFM-ID sobre COCONUT | — | permitido ([741912]) |
| DreaMS, modelo de embeddings | preentrenado con GeMS (GNPS sin anotar); ajuste contrastivo con ~25 000 espectros de MoNA; NIST20 solo para evaluar | sin respuesta ([745604]) |
| DreaMS, cabezas ajustadas para propiedades y huellas | particiones MoNA + **NIST20** | tratar como prohibido |
| SIRIUS / CSI:FingerID | el análisis de CASMI 2016 lo sitúa entre los métodos entrenados con grandes librerías que incluyen METLIN y NIST (Schymanski et al. 2017) | no usar |
| GrAFF-MS (Enveda) | NIST-20, según su repositorio | no usar sus pesos |
| MassFormer, FraGNNet, SCARF, ICEBERG original | la literatura los entrena o evalúa sobre NIST'20 | comprobar el checkpoint concreto; por defecto, no usar |
| MS2DeepScore, Spec2Vec, MS2Query | librerías públicas de GNPS según sus papers | no consultado; revisar la versión concreta |
| FIORA | no revisado | revisar antes de usar |

Notas:

- La distinción dentro de `ms-pred` es explícita: los pesos de MassSpecGym son
  abiertos y los de NIST se dan solo a quien demuestre tener licencia ([742991]).
- El host razonó lo de CFM-ID así: publicado por un laboratorio importante en una
  revista importante, se asume que los autores tenían permiso para distribuir los
  pesos ([743774]). Es una excepción declarada, no un criterio general.
- Sobre DreaMS: el paper dice que el modelo de embeddings se ajustó con MoNA y que
  NIST20 se usó para evaluarlo, pero también que las particiones MoNA + NIST20 se
  usaron para ajustar el modelo en otras tareas (complejidad molecular, huellas). Son
  checkpoints distintos. Usar solo el de embeddings y esperar la respuesta del host.

## Lo que sigue sin respuesta

- Si los recursos **no comerciales** solo quitan el derecho a premio o también afectan
  la posición final y las medallas ([745615], [745072]). El host escribió que se
  reserva el derecho de descalificar cualquier envío que no cumpla o que no pueda
  reproducirse con datos y herramientas permitidos ([741359]).
- Cómo se va a verificar el cumplimiento en soluciones que no optan a premio
  ([744470]). Varios participantes señalan que no hay forma de comprobarlo.

Lectura nuestra: la única posición sin riesgo es construir con `train.parquet`,
COCONUT, PubChem, MassSpecGym y modelos entrenados solo con ellos, y documentar la
procedencia de cada peso.

## Reglas

- **L1.** Nada entrenado con NIST, METLIN ni librerías de fabricantes. La excepción
  única es CFM-ID 4.
- **L2.** De cada modelo externo, anotar en el repo: repositorio, checkpoint exacto,
  datos de entrenamiento y hilo del foro que lo respalda.
- **L3.** En `ms-pred`, usar solo los checkpoints etiquetados MassSpecGym.
- **L4.** DreaMS: solo el modelo de embeddings, y solo cuando el host responda.
- **L5.** No depender de datasets de Kaggle con licencia "Other" o no comercial sin
  una respuesta del host.

[741359]: https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/741359
[741857]: https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/741857
[741912]: https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/741912
[742193]: https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/742193
[742265]: https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/742265
[742991]: https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/742991
[743569]: https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/743569
[743774]: https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/743774
[744338]: https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/744338
[744470]: https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/744470
[745072]: https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/745072
[745134]: https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/745134
[745228]: https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/745228
[745604]: https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/745604
[745615]: https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/745615
