# Ronda 54 — Procedencia de los pesos del simulador, y cómo elegir qué listas reordenar
2026-12-12 · hilo de investigación

## 1. URGENTE — El artículo de ICEBERG dice que sus pesos preentrenados son de NIST

Dato textual del artículo primario de ICEBERG (*Neural spectral prediction for structure
annotation with tandem mass spectrometry*, Nature Methods, `s41592-026-03376-4`; preprint
biorxiv 2025.05.28.656653, versión PMC12154671):

- Entrenamiento: **NIST'20**, restringido a espectros Orbitrap HCD. Tras filtrar, **530.640
  espectros de 25.541 moléculas**, partición 8:1:1.
- Y literal: **«NIST'20 es comercial y requiere licencia, y los pesos preentrenados sólo
  están disponibles para los titulares de licencia.»**

La regla del proyecto es tajante: **prohibido todo lo entrenado con NIST**, y es también
regla de la competencia.

**No estoy afirmando que tengamos un problema.** Hay pesos de ICEBERG **sin** NIST: el
propio artículo de MS-AGG (arXiv 2611.40614) dice que para MassSpecGym **reentrena ICEBERG
sobre el conjunto de entrenamiento de MassSpecGym**, y el repositorio público de ms-pred
distribuye pesos propios. Lo que digo es que **cuál de los dos checkpoints está embebido en
el stack es ahora una pregunta de cumplimiento, no de rendimiento**, y es verificable.

**V54 — verificación de procedencia (minutos, y la pondría por delante de cualquier
+0,011).** Para cada checkpoint de simulador que el notebook carga, ICEBERG y GLACIER:

1. sha256 del archivo de pesos.
2. Contrastarlo con el de la publicación pública de `samgoldman97/ms-pred` o con el del
   dataset de Kaggle del que vino.
3. Anotar qué declara esa fuente sobre sus datos de entrenamiento, con la cita literal.
4. Dejar el recibo en el *ledger* de envíos.

Si la procedencia pública queda documentada, el asunto se cierra y además queda defendible
por escrito si alguien pregunta. Si no se puede documentar, es una decisión de Arturo y no
mía, pero hay que ponérsela delante **antes** del 14-dic, no después.

## 2. Modo negativo: lo que el artículo dice y lo que no cubre

Para leer COV con la expectativa correcta:

- Aductos que el artículo declara soportados: `[M+H]+`, `[M+Na]+`, `[M+K]+`,
  `[M−H2O+H]+`, `[M−2H2O+H]+`, `[M+NH3+H]+`, `[M−H]−`, `[M+Cl]−`, `[M−H2O−H]−`,
  `[M−CO2−H]−`. **Diez.** Y `[M+CHO2]−`, el formiato, **no está en esa lista**: es una
  adición de la versión 2.1 posterior al artículo. O sea que para
  `[M+CH2O2-H]-`, que es el **2,6 %** de los espectros del test visible, **no hay ninguna
  evidencia publicada de calidad de simulación**. Habilitarlo está bien, pero no esperar
  nada de él y no dejar que su ruido arrastre el arco seguro.
- Volumen de datos por modo: **ESI+ 35.129** pares molécula-aducto únicos frente a
  **ESI− 14.035**; con energía de colisión, 391.288 frente a 139.352. El negativo tiene
  **2,5 veces menos** datos.
- Rendimiento por modo: el artículo **no da cifras separadas** en el texto; el pie de figura
  dice que el rendimiento *«no se degrada significativamente»* del positivo al negativo, y
  la figura 2e señala que `[M+H]+` y `[M−H]−` son los que mejor funcionan, lo que los
  autores atribuyen a su abundancia en los datos. La referencia general es top-1 de
  **40,0 %** (IC 39,2-40,8) en partición aleatoria y **33,5 %** en partición por esqueleto,
  para `[M+H]+`.
- Codificación: el aducto entra como **vector one-hot**, más rasgos multi-hot de
  conocimiento químico (modo, metal alcalino, ganancia o pérdida de protón, halógeno,
  pérdida de H2O o CO2, ganancia de NH3). **El artículo no avisa del orden de los índices
  ni de cambios entre versiones**, que es exactamente el riesgo que señalé en la ronda 47.
- Exclusiones declaradas: aductos con carga múltiple o varias moléculas neutras quedan
  fuera, y también los que representan menos del 0,8 % del conjunto, salvo `[M+K]+`.

Lectura para COV: `[M−H]−` es el aducto negativo con mejor base publicada, `[M+Cl]−` tiene
soporte declarado, y el formiato es terreno sin medir. Partir el arco en esos tres niveles
hace el resultado interpretable aunque uno de ellos salga mal.

## 3. Cómo elegir qué listas reordenar: la receta de COSMIC

La pregunta era qué señales publicadas separan moléculas nuevas de conocidas para reordenar
**sólo** esas listas. La respuesta más sólida es **COSMIC** (Hoffmann et al., *Nature
Biotechnology* 2022, `s41587-021-01045-9`), que es precisamente un puntaje de confianza para
anotaciones de metabolitos **ausentes de las bibliotecas espectrales**.

### Sus rasgos, y los podemos calcular todos

1. El puntaje calibrado del candidato líder, como **E-value**.
2. **La diferencia de puntaje entre el líder y el segundo** (el margen).
3. **El número de candidatos** de la lista.
4. La **intensidad total de picos explicada** por el árbol de fragmentación.
5. La **cardinalidad de la huella molecular**.

Rasgos que quedaron con peso cercano a cero: una medida simple de calidad de huella y el
puntaje del árbol de fragmentación. Los casos con **un solo candidato** usan SVM aparte,
porque los rasgos comparativos necesitan al menos dos.

### Dos detalles de diseño que confirman cosas que ya propuse

- Es un **SVM lineal con «direccionalidad forzada»** de los rasgos, de modo que un puntaje
  mayor sólo puede **aumentar** la confianza. Es exactamente la restricción de
  monotonía/no negatividad que recomendé para la fusión aprendida en el encargo a Codex.
  Confirmación independiente, en Nature Biotechnology, de esa elección de diseño.
- **Excluyeron deliberadamente los «metascores»** como conteos de citas o volumen de
  producción, **porque favorecen a los compuestos «blockbuster»**. Es decir: el equipo de
  COSMIC quitó a propósito exactamente el tipo de señal que es nuestro prior de
  popularidad. Apoya la propuesta P53 de la ronda 53 y avisa de dónde se apoya parte de
  nuestro 0,532.

### Sus números

- CASMI 2016: **AUC 0,82** para COSMIC, frente a **0,40-0,55** de MetFrag, MAGMa+, CFM-ID y
  CSI:FingerID.
- **Rango medio de las anotaciones correctas: de 56,5 a 33,9** frente a CSI:FingerID.
- 57 aciertos con FDR por debajo del 10 % en la base de biomoléculas (123 consultas); 16
  aciertos con FDR 0 % en ChemSpider (127 consultas).
- Frente a búsqueda en biblioteca espectral con FDR 5 %: **1.415 contra 52** aciertos a
  20 eV, y **1.701 contra 1** con espectros fusionados.
- Umbrales 0,94 / 0,64 / 0,34 / 0,14 corresponden aproximadamente a FDR 5 / 10 / 20 / 30 %.
- En datos humanos, con umbral 0,64, **436 anotaciones de alta confianza, de las cuales 315
  no tenían ningún espectro MS/MS de referencia**. Es decir: el puntaje funciona justo donde
  nos importa.

### Dos avisos suyos que hay que respetar

- *«El número de candidatos en la base de estructuras tuvo un efecto fuerte»* en la
  separación, mientras que la masa no. Y advierten que *«las tasas de anotación correcta se
  deterioran si la base en la que buscamos se hace demasiado grande»*. Nuestro pool es
  enorme, así que ese efecto nos aplica con fuerza.
- *«No debe confundirse con la probabilidad de que la anotación sea correcta»*, y el umbral
  0,64 viene *«sin garantía en ninguna dirección»*.

### Y el límite de cumplimiento, que es decisivo

COSMIC se entrenó con **MassBank, GNPS y NIST 2017**. Por tanto **sus pesos están
prohibidos para nosotros**. Lo portable es **la receta de rasgos y la forma del modelo**,
no el modelo. Ajustarlo nosotros sobre nuestros paneles es legal y es barato.

## 4. Propuesta: C54, selector de listas para B

El resultado que motiva esto es el del hilo de experimentos: en las **19 cabezas donde A y B
difieren, B acierta 8 y A ninguna**. La divergencia de B ya está cayendo donde A se
equivoca. La pregunta es cómo **ampliarla sin romper las cabezas que A acierta**.

**C54 — confianza estilo COSMIC como selector, no como reordenador.**

1. Calcular, por lista y sin etiquetas, los rasgos de COSMIC que ya tenemos: margen del
   líder sobre el segundo en la fusión, número de candidatos, `library_max`, intensidad
   explicada por el canal de fragmentos cuando esté disponible, y cardinalidad de la huella
   del líder.
2. Ajustar un **modelo lineal con direccionalidad forzada** (no negatividad) sobre una mitad
   de las 357 limpias, agrupando por esqueleto, para predecir «el líder actual es correcto».
   Calibrar con Platt. Leer la otra mitad **una sola vez**.
3. **Usarlo sólo para decidir dónde actúa B.** En las listas de confianza alta, B deja el
   puesto 1 intacto. En las de confianza baja, B aplica su reordenamiento agresivo.

Por qué merece la pena: concentra la divergencia de B donde A probablemente falla, que es lo
que el 8 contra 0 sugiere que ya ocurre por accidente, y **no puede empeorar** las cabezas
de confianza alta porque ahí no toca nada. Es un selector, no una señal nueva: no necesita
que descubramos nada sobre fragmentación.

Criterio de éxito, el mismo del encargo a Codex: más primeros puestos ganados que perdidos
frente a B actual, IC95 que no cruza el cero, cero verdades que salgan de los 25, y
**reportar cuántas cabezas más difieren de A** — que aquí es el objetivo explícito, no un
efecto secundario. Myco aparte.

## 5. Lo que esta ronda no afirma

No afirma que el stack use pesos de NIST: afirma que el artículo primario dice que sus pesos
preentrenados son de licencia NIST, que existen alternativas públicas, y que **cuál tenemos
es verificable y hay que verificarlo**. No afirma que el AUC 0,82 de COSMIC se transfiera a
nuestro panel, que es más pequeño y de otra composición. Y no afirma que C54 gane: afirma
que, por construcción, no puede empeorar las cabezas de confianza alta, y que su criterio lo
puede matar en una tarde de CPU.
