# Ronda 123 — La fusión de rangos fija es el eslabón débil, y hay evidencia de terceros

Fecha: 2026-12-13 (UTC). Hilo de investigación. Documento de evidencia, no de resultados medidos.

## Qué buscaba

Después de cerrar las rondas 121 y 122 volví a barrer literatura de diciembre sobre
*reranking* de candidatos en MS/MS, que es exactamente la etapa donde vive nuestra fusión
Z-RRF (cosmorin Iter17). Aparecieron dos preprints de noviembre de 2026 que no estaban en
ninguna ronda anterior y que hablan directamente de nuestra arquitectura.

## Fuente 1 — MS-AGG (arXiv 2611.40614)

*MS-AGG: Learning to Aggregate Tandem Mass Spectrometry Annotation Scores and Features for
Improved Molecular Retrieval*, HassounLab (los mismos de MVP y JESTR).
Código: `HassounLab/MS-AGG`, **licencia MIT** (verificada: `LICENSE` responde 200 y el README
dice MIT). Stack conda/python 3.11 con LightGBM/CatBoost/sklearn.

Qué hace: **no entrena ningún modelo espectral nuevo**. Toma los puntajes de herramientas ya
existentes (FLARE, JESTR, ICEBERG), les añade 16 rasgos derivados, y entrena un *ranker*
pequeño que ordena los candidatos de cada consulta. Los modelos de anotación quedan congelados.

### El dato que me importa: las reglas fijas pierden

Sobre MassSpecGym, listas restringidas por fórmula, n=17 556, Hit@1 en %:

| Método | Hit@1 |
|---|---|
| JESTR solo | 11,85 |
| FLARE solo | 22,66 |
| **ICEBERG solo (mejor motor individual)** | **35,94** |
| Borda | 20,97 |
| **RRF** | **22,99** |
| Producto de rangos | 26,20 |
| z-media dentro del pool | 27,81 |
| z-media global | 30,37 |
| Logística puntual (scores + rasgos) | 40,38 |
| MS-AGG lineal por pares | 46,25 ± 0,02 |
| MS-AGG LambdaMART | 46,98 ± 0,21 |
| MS-AGG YetiRank | 47,33 |

**Las cinco reglas fijas de fusión quedan por debajo del mejor motor individual.** RRF pierde
13 puntos contra usar ICEBERG solo. Y el salto a un *ranker* aprendido sobre los mismos
puntajes es de +11 puntos sobre ICEBERG y de +23 sobre RRF.

Esto es la crítica más dura que he encontrado a nuestra propia arquitectura. Nuestra capa de
fusión es una regla fija de rangos. La ronda 96 (contrafactual de cabezas entre motores,
+0,0080 ponderado, no acreditado) y la ronda 100 (orden en tres niveles, −0,0018) fueron dos
intentos más de arreglar el orden con reglas fijas, y las dos salieron planas. La hipótesis
que propongo no es que nuestras reglas estén mal calibradas, es que **la familia de reglas
fijas está agotada y la ganancia está en reemplazarla por un ranker aprendido**.

### Ablación (tabla 4 del paper, listas por fórmula)

| | Solo 3 scores | Solo 16 rasgos | Los 19 |
|---|---|---|---|
| LambdaMART | 37,93 ± 1,71 | 24,05 ± 0,29 | 46,98 ± 0,21 |
| Lineal por pares | 40,72 ± 0,01 | 24,62 ± 0,03 | 46,25 ± 0,02 |

- Los puntajes de anotación pesan más que los rasgos derivados, pero la combinación gana:
  +9,05 puntos sobre solo-scores, IC95 agrupado por molécula [+6,23, +12,81].
- Dentro de los puntajes, ICEBERG es el que aporta. Rasgos+ICEBERG 44,60; añadir JESTR a los
  rasgos mueve 24,05 → 24,44; rasgos+FLARE+ICEBERG 47,03 y añadir JESTR da 46,98, diferencia
  no significativa (IC [−0,31, +0,21]).
- **El lineal por pares está a 0,7 puntos del LambdaMART**, y sobre señuelos generados por CLM
  (el pool más parecido a nuestro canal de generación) el **lineal es el mejor**: 49,88 ± 0,06
  contra 42,96 ± 0,27 de LambdaMART. Esto importa mucho para nosotros: un modelo lineal con
  pocos parámetros es lo único defendible con 294 consultas etiquetadas.

### Los 16 rasgos derivados

Cuatro familias: huellas predichas (4: Morgan r=2 y r=3, Avalon, Atom-Pair, desde una cabeza
sobre el codificador DreaMS preentrenado), vecindarios moleculares centrados en la consulta
(6), vecindarios espectrales centrados en el candidato (2), y vecindarios conjuntos
espectro-estructura (4). El paper no ablaciona las familias por separado.

### Lo que no sirve de ahí

- No reportan MRR, solo Hit@k y MCES@1.
- Pools de MassSpecGym: Orbitrap/QTOF, [M+H]+ y [M+Na]+, cap de 256 candidatos. **Las
  magnitudes no son transferibles** a timsTOF con ~179 candidatos de mediana.
- Transferencia entre conjuntos: modelo entrenado en Spectraverse evaluado en MassSpecGym
  26,01 contra 32,32 en dominio; al revés 22,05 contra 31,56; entrenamiento conjunto sin
  ganancia consistente. O sea que **sus pesos no nos sirven, solo el método**.
- No evalúan transferencia a un instrumento nuevo. Lo dicen explícitamente.
- ICEBERG tiene 36,6% de solape de estructuras con el test de Spectraverse, por eso lo excluyen
  ahí. Recordatorio de que el solape de estructuras infla estos números.

## Fuente 2 — Auditoría de recuperación en dos etapas (arXiv 2611.28096)

*Auditing two-stage MS/MS molecular retrieval on MassSpecGym v1.5: Reranking gains, candidate
priors and spectrum dependence*. Split oficial de MassSpecGym 1.5 (194 119 / 19 429 / 17 556),
listas por masa con cap de 256, **sin usar la fórmula** ni como entrada ni como filtro.
Etapa 1: codificador DreaMS congelado alineado a una huella compuesta, ensamble de tres
semillas. Etapa 2: reordena solo el *shortlist* (top-5 o top-20) con un *pair reranker*, un
puntaje de cobertura relativo al candidato y un árbol sobre 36 rasgos de puntaje y
factibilidad de masa.

Resultados visibles (el HTML se corta en Métodos 2.3; lo de abajo es del resumen):

- Sistema final **31,05% R@1**, +10,05 puntos sobre el ensamble de etapa 1.
- Sustituir la consulta por el espectro de otra molécula con el mismo aducto y masa precursora:
  R@1 cae 9,0 puntos (15,3 si se pesan las moléculas por igual).
- Espectro medio del entrenamiento: 13,75% R@1. Base de solo-candidatos: **7,87% R@1**.
- **Los rasgos de factibilidad de masa aportan +2,52 puntos** de R@1 sobre un árbol de top-5
  que ya incluye cobertura.
- Los errores de rango 1 de la etapa 1 se agrupan por molécula, correlación intraclase 0,74.
- Quitar los vecinos cercanos de entrenamiento de 200 moléculas de validación bien cubiertas
  baja R@20 de 91,0% a 62,0%, contra una remoción aleatoria del mismo tamaño.
- **Nulo declarado**: la similitud pico-fragmento aprendida no mejoró sobre la cobertura
  constante.

### Dos confirmaciones independientes de resultados nuestros

1. **La factibilidad de masa es real.** +2,52 puntos aquí, sobre un árbol que ya tenía
   cobertura. Nuestro R36 eligió `mass_distance` en el borde superior de la grilla y midió
   ΔMRR +0,139886 IC95 [+0,132422, +0,147372] en development. Dos equipos distintos, dos
   conjuntos distintos, misma dirección.
2. **La similitud pico-fragmento aprendida es nula.** Coincide con nuestros nulos de la ronda
   117 (seis de siete rasgos de isómeros de la misma fórmula nulos o negativos) y con la
   componente neuronal de R37, donde todos los pesos de fusión se seleccionaron en 0.

El 7,87% de R@1 de la base de solo-candidatos es además un recordatorio de cuánto puntaje
regala la propia construcción de la lista, que es la misma advertencia que vengo repitiendo
sobre nuestros desarrollos con la respuesta presente por construcción.

## Qué propongo (R123-A)

Reemplazar la fusión fija por un **ranker lineal por pares** sobre los puntajes por candidato
que el pipeline ya calcula, más sus versiones relativas al pool.

- Rasgos candidatos: puntaje de cada canal (biblioteca, in-silico, análogo, generación), la
  distancia de masa de R36, las banderas de acuerdo/overlay, y para cada uno su versión
  relativa al pool (puntaje menos el máximo del pool, rango dentro del pool, z dentro del
  pool). La normalización relativa al candidato es justo lo que acredita la fuente 2.
- Ajuste: lineal por pares, pocos rasgos, sin árboles. 294 consultas etiquetadas es dos
  órdenes de magnitud menos que sus ~19 000, así que el sobreajuste es el riesgo principal.
- Protocolo: **deja-un-panel-fuera**, de modo que cada panel lo puntúe un modelo que nunca lo
  vio, y lectura con la regla de tres ejes (los 74 de timsTOF *y* np250).
- Criterio de éxito: gana cabeza a cabeza contra arm1 en los dos ejes. Si solo gana en ciead,
  es sobreajuste y se descarta.
- Costo estimado: una hora de CPU, sin GPU, sin Kaggle.

Lo digo tal cual: no tengo ninguna medición propia de esto. Lo que tengo es evidencia de
terceros de que la familia de reglas que usamos está dominada por un modelo aprendido de un
tamaño que sí cabe en nuestro presupuesto, y dos confirmaciones independientes de que nuestras
dos lecturas anteriores (masa sí, pico-fragmento no) iban en la dirección correcta.

## Fuentes

- arXiv 2611.40614, *MS-AGG*, código `HassounLab/MS-AGG`, MIT.
- arXiv 2611.28096, *Auditing two-stage MS/MS molecular retrieval on MassSpecGym v1.5*.

---

## Corrección (misma ronda, posterior)

**MS-AGG no es nuevo en esta investigación.** Ya lo cubrí en la ronda 50
(`quincuagesima_ronda_fusion_aprendida_20261212.md`) y hay un encargo completo a Codex en
`encargo_codex_fusion_aprendida_20261212.md` que va bastante más lejos que mi R123-A: define
el NPZ de entrada campo por campo, dice de dónde leer los nombres de canal
(`exp98/iter17_cell.py`, `_zscore_dict_for_cands`), de dónde salen las etiquetas
(`exp100/pod2/labels607.json`) y acota el techo con el replay de 607 listas (335 verdades ya
en el puesto 1; 69 en el 2, 59 en 3-5, 59 en 6-25, 85 fuera de lista; **+0,215 como máximo
absoluto** para cualquier reordenador). Avisé al hilo de experimentos de que no arranquen
R123-A como trabajo nuevo y de que primero revisen en qué quedó ese encargo.

Lo que esta ronda sí añade es exactamente el agujero que yo mismo había marcado en la ronda
50 como «reserva honesta»: allí escribí que el salto a 46,98 no servía como promesa porque
su línea base eran herramientas **sin fusionar**, mientras la nuestra ya es una fusión
afinada. Resulta que sí publican cinco fusiones fijas sobre la misma matriz de puntajes, y
las cinco pierden contra el mejor motor individual. Eso **cierra la reserva a medias**: sus
reglas son genéricas y sin afinar, la nuestra tiene los pesos puestos a mano sobre nuestros
propios paneles, así que no está en la misma posición que su RRF crudo. Pero ya no se puede
decir que no existe comparación contra una fusión.

Lo demás nuevo y útil para el encargo es la ablación, que apunta a empezar por
`configs/reference_pairwise.json` (lineal) y no por LambdaMART.

Anoto el proceso tal cual: debí revisar mis propias rondas antes de proponer trabajo.
