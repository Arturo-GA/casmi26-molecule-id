# Arquitecturas: principios de diseño y propuestas para probar (4-oct-2026)

Síntesis de `FORUM.md`, `PUBLIC_PIPELINES.md`, `PAPERS.md` y `PAST_COMPETITIONS.md`
convertida en decisiones de diseño. Cada afirmación lleva una marca:

- **[medido]**: lo midió otro (participante o paper); la fuente está en los otros docs.
- **[aritmética]**: se deduce de la métrica o de cifras medidas.
- **[hipótesis]**: propuesta nuestra, sin probar. No tomarla como hecho.

Nada de este documento está medido por nosotros todavía. El orden de trabajo y los
criterios para aceptar o descartar cada cosa están en `BACKLOG.md` y `VALIDATION.md`.

## 1. El problema en números

```
LB ≈ f1·c1 + f2·ρ·c2 + f3·c3
```

con f = fracción de cada clase, c = MRR dentro de la clase y ρ = fracción de la clase 2
cuya respuesta está en el pool.

- f1·c1 ≈ 0.15 y está saturado: c1 ≈ 0.87–0.93 con búsqueda por entropía. [medido]
- Con el pool COCONUT ∪ train, f2·ρ se ajusta en ~0.27 y el techo con ranking perfecto es
  ~0.43. [medido, con el ajuste de prvsiyan]
- El mejor notebook público sin fuga está en 0.405 y los líderes en 0.44–0.47. Ya hay
  gente por encima del techo de ese pool: o sacan puntaje de fuera de él (canal de
  PubChem, candidatos generados) o las proporciones de clase no son las que se creen.
  [aritmética]
- Nuestro exp_000: 0.230.

Tres frentes, en orden de evidencia:

1. Ordenar bien dentro de la misma fórmula (el 40 % de los casos de clase 2 tiene la
   respuesta en la lista pero no primera; +0.27 de MRR de clase 2 disponible). [medido]
2. Traer respuestas de fuera del pool sin diluir (clase 2 que está en PubChem pero no en
   COCONUT).
3. Clase 3.

### 1.1 La métrica dice cómo mezclar fuentes

Con una sola respuesta correcta, el MRR esperado de una lista es `Σ p_i / rango(i)`, donde
`p_i` es la probabilidad de que el candidato i sea la respuesta. Se maximiza ordenando por
`p_i` de mayor a menor, venga el candidato de donde venga. [aritmética]

Consecuencia: el problema de "cómo meter candidatos de PubChem o generados sin dañar" es
un problema de **calibración entre fuentes**, no de ranuras. Las ranuras fijas de los
notebooks públicos (2, 4, 6, 8, 10 o 4, 8, 12, 16, 20) son una calibración tosca hecha a
mano.

Valor de cada puesto: 1 → 1.00, 2 → 0.50, 3 → 0.33, 4 → 0.25, 5 → 0.20, 10 → 0.10,
16 → 0.06, 25 → 0.04.

Cuánto cuesta insertar un candidato externo, usando la distribución de rangos medida en
clase 2 (respuesta en el puesto 1 el 58 %, en el 2 el 14 %, en el 3 el 9 %, en 4–25 el
16 %): [aritmética]

- Insertarlo en el puesto 2 empuja todo lo demás un lugar: costo esperado ≈ 0.033. Gana
  0.5 si es la respuesta. Punto de equilibrio: p ≈ 6 %.
- Insertarlo en el puesto 1: costo ≈ 0.32 (casi todo por desplazar un primer puesto
  correcto). Punto de equilibrio: p ≈ 24 %.
- Si la molécula es probablemente de clase 3 o de fuera del pool, el costo baja en
  proporción, porque no hay acierto que desplazar.

Y el otro lado: los puestos 16–25 valen entre 0.04 y 0.06. Aunque toda la clase 3 (39 %)
se acertara en el puesto 16, sumaría 0.024. Con tasas realistas, "meter candidatos nuevos
en la cola" queda por debajo del ruido. Los candidatos de fuera del pool solo rinden si
entran arriba, y solo deben entrar arriba con probabilidad calibrada. [aritmética]

## 2. Principios

**P1. Medir retención por clase en cada poda.** Toda poda basada en una feature que por
construcción falta en una clase borra esa clase: el tope de 80 candidatos por similitud de
librería y masa retiene 0.992 de clase 1 y 0.752 de clase 2, y costó 0.053 de leaderboard.
[medido]

**P2. El pool crece solo al ritmo del ranker de isómeros.** Añadir PubChem sin más baja la
clase 2 de 0.73 a 0.38 incluso con el modelo de huella. Compensa solo si
`g > 0.35·ρ/(1−ρ)`. Quien lo reporta como positivo lo hace con un ranker que separa
isómeros. [medido]

**P3. Los isómeros se separan con evidencia que depende de la conectividad.** El Tanimoto
contra análogos premia casi-duplicados de los análogos; la respuesta suele ser un derivado
(Tanimoto 0.83 con su mejor análogo) y el ganador equivocado, otra molécula de la misma
fórmula (Tanimoto 0.48 con la respuesta). Lo que ve la conectividad: fragmentación in
silico (correlación 0.058 con el canal de análogos) y modelos molécula → espectro
(46–70 % de top-1 en MassSpecGym frente a 15–43 % de los codificadores). [medido]

**P4. Un modelo directo es buena feature y mal juez único.** En 95 % de las búsquedas de
FOAM aparece un señuelo que ICEBERG puntúa mejor que la respuesta. Usarlo dentro del
ranker, normalizado por molécula, nunca como criterio único ni como objetivo de una
búsqueda. [medido]

**P5. Entrenar con la distribución de inferencia, en cuatro ejes.** [medido]
- Negativos: los candidatos reales de la ventana de masa, no el batch (47.5 % frente a
  19.5 % en MSAlign; FPNet usa 63 señuelos de ±10 ppm; ICEBERG, 50 % isómeros y 50 %
  mutaciones).
- Entrada: un modelo entrenado con espectros fusionados debe recibir fusionados, y al
  revés (±0.02).
- Instrumento: los modelos de huella públicos hacen ~0.80 en librerías públicas y ~0.49
  en productos naturales de timsTOF.
- Aducto y polaridad: MassSpecGym es casi todo `[M+H]+` positivo; el test tiene diez
  aductos y ~20 % negativo. Los modelos entrenados solo con MassSpecGym fallan fuera de
  `[M+H]+` (0.09 % en sodio para el modelo de ajuste en test; GLACIER se apaga fuera de
  `[M+H]+` en los notebooks públicos).

**P6. No seleccionar el modelo con la misma distribución con la que se evalúa.** El
checkpoint que validaba +0.027 mejor puntuó −0.024 en el leaderboard. Tres conjuntos:
entrenamiento, selección de checkpoint (otra librería o familia de instrumento) y paneles
de evaluación. [medido]

**P7. Calibrar la mezcla entre clases, no sumar a mano.** La similitud de librería con
peso fijo baja la clase 2 de 0.52 a 0.27. El peso de clase es la constante de más palanca
y su óptimo se mueve cuando cambia un canal. [medido]

**P8. Buscar complementariedad, no fuerza.** Suman los canales con errores distintos:
fragmentación + análogos; FLARE + codificador global (correlación 0.34); siete puntuadores
de MSAlign con menos de 5 % de solapamiento; el consenso de seis herramientas en CASMI 2016. Promediar logits de modelos de huella entrenados por separado no suma (cada uno
tiene su escala): combinar como features del ranker o por rangos. [medido]

**P9. Decidir con el ruido delante.** Leaderboard público: error estándar de ~0.016 entre
dos envíos. Semilla del ranker: ±0.006. Una curva suave sobre varios valores de un
parámetro es evidencia; un punto suelto no. [medido]

**P10. Desconfiar de toda feature que revele de dónde viene el candidato.** En simulación
la respuesta siempre es una estructura de librería: `src`, NP-likeness o pertenencia a
bases curadas dan 0.94 donde lo honesto es 0.55, y luego dañan el leaderboard. Un prior de
popularidad bien controlado vale +0.002. [medido]

**P11. La fórmula no filtra; los fragmentos sí informan.** 72 % de los candidatos de la
ventana ya comparten la fórmula verdadera; predecir la fórmula reduce 1.4×. La información
de fórmula útil es la de los fragmentos (subfórmulas por pico), que es la entrada de MIST,
MVP y FLARE. [medido]

**P12. Higiene de datos antes que modelo.** Formiato mal etiquetado (6.9 % de las filas
con aducto inconsistente), dímeros que el test no tiene, precursores absurdos, etiquetas
en conflicto, desfase de 0.5 mDa en positivo, sesgo de +1.4 ppm del precursor. [medido]

## 3. Componentes

### 3.1 Limpieza de la librería de referencia y de entrenamiento

Reglas concretas, todas baratas: [medido el defecto; hipótesis que corregirlo sume]

- Descartar filas cuya masa neutra (precursor y aducto etiquetado) difiera más de 10 ppm
  de la masa exacta de la estructura, salvo que otro aducto de la tabla la explique; en
  ese caso corregir el aducto. `precursor_error_ppm` ya trae el dato.
- Descartar precursores fuera de 50–2 000 m/z y dímeros/trímeros para todo lo que sea
  entrenamiento de modelos orientados al test.
- Normalizar la familia de instrumento (timsTOF, Orbitrap, QTOF, trampa, otro) y la
  energía a número.
- Resolver los pares de espectros idénticos con etiqueta distinta: descartar ambos.
- Una sola clave de identidad en todo el código: la de la métrica (SMILES sin
  estereoquímica → tautómero canónico de RDKit 2026.03.3 → InChIKey14).

### 3.2 Representación del espectro

- Para búsqueda en librería y análogos: lo que ya hay (piso 0.2 %, top-256, tolerancia
  0.01 Da, entropía con ponderación) está medido como bueno. [medido]
- Para modelos: token por pico con m/z y pérdida neutra en embedding sinusoidal más
  intensidad raíz; hasta 128 picos eligiendo como mucho 8 por ventana de 50 Da; token
  global con precursor, energía, modo, aducto e instrumento. [medido: FPNet]
- Para comparar contra espectros predichos: 20 picos más intensos, pico del precursor
  enmascarado, similitud de entropía, energías sumadas. [medido: ICEBERG]
- Varios espectros por molécula: consenso antes de rankear (+10 puntos en MVP), pero
  respetando P5. [medido]
- Alternativa al consenso plano [hipótesis]: codificador jerárquico (picos → un vector
  por espectro → atención sobre los espectros de la molécula). Motivo: el consenso plano
  mezcla aductos y polaridades distintos en una sola lista, donde el mismo m/z significa
  cosas distintas; el modelo público usa el aducto del primer espectro para toda la
  lista.
- Limpieza guiada por fórmula [hipótesis]: como la fórmula del candidato es conocida,
  conservar para puntuar a ese candidato solo los picos explicables como subfórmula suya.
  Es el paso "químico" de Denoising Search aplicado por candidato. Apunta al 93 % de
  picos por debajo del 1 %.
- Calibración dentro de la corrida [hipótesis]: estimar el desfase de m/z de fragmentos
  del test oculto a partir de los aciertos de librería de alta confianza (clase 1) y
  corregirlo, en vez de asumir +0.5 mDa. Solo afecta a canales con tolerancia estrecha.

### 3.3 Librería y análogos

Canal saturado: no rinde más con más análogos, ventana más ancha, tres espectros por
estructura, normalización por instrumento ni consenso suave. [medido] Lo único que queda
abierto:

- Clase 1 cuando el único espectro de referencia es de otro aducto u otra familia de
  instrumento (un notebook público usa librería con desplazamiento de aducto y prefiere
  representantes de timsTOF; sin cifra aislada).
- Usar el análogo para *localizar* la modificación y así separar derivados posicionales
  (3.6).

### 3.4 Codificador espectro → huella

Receta que funciona [medido]: FPNet de `PUBLIC_PIPELINES.md` §2 con negativos de la
ventana, aumentación, fusión de espectros en entrenamiento y mejor checkpoint por
validación.

Mejoras propuestas, de menor a mayor costo:

1. Selección de checkpoint en un split de otra familia (P6) y lotes con mitad timsTOF.
   [hipótesis; el foro lo está probando sin resultado publicado]
2. Entrenar con train completo más el release de Enveda-180. [estimación ajena: +0.005 a
   +0.010]
3. Negativos más duros: mezclar en los señuelos isómeros de la misma fórmula sacados de
   PubChem, no solo del pool. Prepara al modelo para el canal de PubChem. [hipótesis,
   apoyada en ICEBERG y MSAlign]
4. Preentrenar con espectros simulados del pool (3.5 y arquitectura D). [medido en
   benchmark: 9.6 % → 53.8 %; sin probar aquí]
5. Varias vistas del mismo modelo como features separadas del ranker en vez de promediar
   logits (el motor público tiene una familia `model_views`).

### 3.5 Modelo directo (molécula → espectro)

Es la palanca con más respaldo para P3 y la que el estado del arte público usa peor (sin
adaptar, con aductos que no cubre, dentro de un presupuesto de tiempo que alcanza a pocos
candidatos).

**Qué construir.**

1. *Afinar* ICEBERG o GLACIER con `train.parquet`: todos los aductos del test, las dos
   polaridades, energía en eV desde `collision_energy_ev`, y un tramo final solo con
   timsTOF. Punto de partida: pesos de MassSpecGym (permitidos). [hipótesis: la ganancia
   viene de P5; costo de referencia de ICEBERG, ~23 horas de GPU para 530k espectros]
2. *Ajuste contrastivo* contra los rivales reales: para cada espectro de entrenamiento,
   señuelos de la misma fórmula tomados del pool y de PubChem. [medido en NIST'20 con
   GLACIER: +14 a +19 puntos de top-1]
3. *Features por candidato* para el ranker: similitud de entropía por espectro y agregada
   (máximo, media ponderada con peso 4 si el espectro tiene ≥ 5 picos y 1 si no), z-score
   y rango dentro de la molécula y dentro del grupo de la misma fórmula, fracción de
   intensidad observada explicada, fracción de intensidad predicha que no aparece.

**Biblioteca in silico del pool** [hipótesis; precedentes: ISDB, DeepMet, la auditoría].
En vez de ejecutar el modelo directo dentro de la corrida sobre los 60 mejores, precalcular
fuera de línea el espectro predicho de **todo** el pool (712k estructuras) para los
aductos principales y las energías 20/40/60 eV, guardar los 20 picos principales y
adjuntarlo como dataset. En la corrida es una búsqueda por entropía más, en CPU, sobre
todos los candidatos de la ventana.

- Convierte el modelo directo en canal de primera etapa en vez de reordenador de cola.
- Mantiene el envío en CPU.
- Orden de magnitud: 712k × 4 aductos × 3 energías ≈ 8.5 millones de predicciones; a
  100–370 por segundo (GLACIER) son 6–24 horas de GPU, una sola vez; con ICEBERG en una
  T4 (40 por segundo) serían ~60 horas. ~1.5 GB guardando 20 picos.
- La misma biblioteca sirve de dato de preentrenamiento para 3.4.
- No escala a todo PubChem, sí a un nivel filtrado (por ejemplo PubChemLite, 386k).
- Prueba barata previa: ISDB ya trae espectros de CFM-ID 4 para ~300k productos naturales
  de LOTUS en ambas polaridades. Medir si la similitud contra ISDB añade algo al ranker
  antes de invertir en el modelo afinado.

**Límites conocidos.** No modelan reordenamientos; 10–20 % de la intensidad queda fuera de
lo que pueden generar; rinden peor en moléculas grandes; FIORA solo sirve a energía baja
(una ruptura); la precisión cae en andamios no vistos. [medido]

### 3.6 Especialista en isómeros

El 98 % de los errores con la respuesta en la lista son entre candidatos de la misma
fórmula, y solo un tercio de las moléculas se decide ahí. Un ranker general reparte su
capacidad en separar fórmulas, que ya es fácil. [medido el diagnóstico]

Propuesta [hipótesis]: segunda etapa que solo ve el grupo de la misma fórmula del
candidato líder (más los grupos con probabilidad no despreciable) y se entrena solo con
conjuntos de isómeros.

- Features relativas al grupo de fórmula, no a toda la ventana: rango y margen del modelo
  directo, de `f·z`, de la fragmentación.
- Parsimonia de fragmentación: fracción de intensidad explicada con una ruptura, con dos,
  penalización ×0.6 a las de dos, intensidad lineal, tolerancia 0.005 Da, hidrógenos de
  −2 a +3. [medido en panel ajeno: +0.023 fuera de muestra]
- Consistencia con el análogo [hipótesis, basada en ModiFinder]: tomar el mejor análogo y
  la diferencia de masa con la consulta. Los picos de la consulta que coinciden con el
  análogo sin desplazar deberían explicarse con fragmentos del candidato que no contienen
  el sitio modificado; los que coinciden desplazados, con fragmentos que sí lo contienen.
  Un candidato que coloca la modificación en el sitio equivocado falla esa prueba aunque
  su Tanimoto con el análogo sea igual. Es la única señal propuesta que distingue
  derivados posicionales usando el análogo.
- Reordenador cruzado [hipótesis]: en lugar de un vector por espectro y otro por
  molécula, puntuar el par (espectro, candidato) con interacción pico–átomo (FLARE) o con
  picos anotados por subfórmulas del candidato. Con ≤ 200 candidatos por molécula el costo
  es asumible. Se entrena con softmax sobre el conjunto real de candidatos.
- Métrica de desarrollo: panel de isómeros (`VALIDATION.md`), no el MRR global.

### 3.7 Pool por niveles con probabilidad calibrada

[hipótesis de diseño, deducida de 1.1 y de P2]

- Nivel 0: COCONUT ∪ train. Se rankea como hoy.
- Nivel 1: PubChem (o PubChemLite) dentro de la ventana, propuesto en dos pasadas como el
  canal público (`f·z` parcial barato → top 5 000 → `f·z` completo → top 25 que no estén
  en el nivel 0).
- Nivel 2: generados (derivados de análogos, generador).

En vez de ranuras, un calibrador final asigna a cada candidato
`p = P(nivel de la respuesta | molécula) × P(candidato | nivel, evidencia)` y la lista se
ordena por p.

- `P(nivel | molécula)` sale de features de la molécula, no del candidato: mejor similitud
  de librería, mejor similitud de análogo, probabilidad del primero del nivel 0, margen
  entre primero y segundo, número de candidatos, diferencia entre el mejor `f·z` de
  PubChem y el mejor del pool (la compuerta pública usa justo esta última). La confianza a
  nivel de ranking es la que funciona; la de la huella no. [medido]
- Los priors de nivel son el equivalente de `W1` y se barren igual, contra el leaderboard
  y contra simulaciones.
- La simulación para entrenarlo: retirar la estructura del nivel 0 y de la librería y
  dejarla solo en el nivel 1. Ojo con P10: las moléculas de holdout son más "populares"
  que la clase 2 real, y borrar la respuesta sobreestima ~3× lo que alcanza un generador.
  [medido]

### 3.8 Ranker final

- Mantener lo medido: simulaciones por clase, peso de clase barrido, profundidad
  re-barrida al cambiar canales, 3 priors estrechos × 3 o más semillas.
- Features relativas calculadas sobre el mismo conjunto de candidatos en entrenamiento e
  inferencia (P1).
- LambdaRank por molécula en lugar de clasificación puntual [hipótesis; el linaje público
  ya usa uno por pares para la cola].
- Deduplicar por la clave de la métrica antes de cortar a 25 (8 % de tautómeros
  duplicados).
- Nunca rellenar con cadenas inválidas.

### 3.9 Clase 3

Lo que hay [medido]: los generadores aciertan poco y su límite es el codificador de
huella; los errores son isómeros de posición; fallan por encima de 500–800 Da y en aductos
distintos de `[M+H]+`; el refinamiento con un modelo directo ayuda (+5 puntos en DiffMS);
ordenar por frecuencia de muestreo es la señal de confianza que usan todos.

Opciones, de menor a mayor costo:

1. Derivados de análogos con las transformaciones biosintéticas frecuentes (ya en
   `STRATEGY.md`, capa 2; el motor público tiene una familia `derivation`). Un
   participante los añadió de forma ingenua y no movió nada (0.337 → 0.335). La diferencia
   tiene que estar en *dónde* se insertan (3.7) y en *cuál* derivado posicional se elige
   (3.6).
2. Generador huella → molécula ya entrenado (FRIGID base: 6.6 s por espectro; pesos con
   MIST de MassSpecGym), ordenado por frecuencia y por el modelo directo.
3. Nada de lo anterior entra por encima del puesto que su probabilidad calibrada
   justifique (1.1).

## 4. Cuatro arquitecturas, de menor a mayor riesgo

**A. Paridad pública endurecida.** Los cuatro canales del linaje público (librería,
análogos, fragmentación, FPNet) con ranker calibrado, más las correcciones baratas:
limpieza 3.1, sin tope de candidatos, estereoquímica fuera, deduplicación por clave de
métrica, semillas fijas, checkpoint elegido en otro split. Es lo que `STRATEGY.md` llama
capa 0 + canal 4. Referencia pública: 0.335–0.341.

**B. A + especialista en isómeros.** Añade el modelo directo (primero ISDB y pesos de
MassSpecGym como prueba, después afinado) y la segunda etapa de 3.6. Referencia pública:
el linaje que añade ICEBERG/GLACIER sin adaptar, canal de PubChem y candidatos generados
está en 0.373–0.405; no se sabe cuánto de eso es el modelo directo.

**C. B + pool por niveles calibrado.** Añade el nivel de PubChem con el calibrador de 3.7
en lugar de ranuras. Es donde está el puntaje que el pool de nivel 0 no puede dar.

**D. C + codificador entrenado con la biblioteca in silico + clase 3 con compuerta.** La
biblioteca de 3.5 se usa también para preentrenar el codificador sobre las estructuras del
pool (que en clase 2 incluye la respuesta), y los candidatos generados entran por el
calibrador.

Cada letra incluye a la anterior y se puede enviar por separado. A y B se pueden mantener
en CPU en la corrida si el modelo directo se precalcula; el canal de PubChem de C necesita
GPU o un nivel filtrado más pequeño.

## 5. Qué cambia respecto de STRATEGY.md e IDEAS.md

- El objetivo de 0.353 quedó atrás: público sin fuga 0.405, líderes 0.44–0.47.
- "Para superar hay que mover el recall" se confirma: ya hay equipos por encima del techo
  del pool COCONUT ∪ train. Pero antes del recall hay +0.27 de MRR de clase 2 en ordenar
  isómeros, y sin eso el recall extra diluye (P2).
- Capa 1, huella de consenso: como puntuador en lugar del máximo sobre análogos está
  medida peor (0.43 frente a 0.52). Como feature adicional no está medida; prioridad baja.
- Capa 1, peso por instrumento: normalizar la similitud de análogo por instrumento no
  sumó (0.517 frente a 0.521). Preferir representantes de timsTOF sí lo usa el motor
  público.
- Capa 1, canal de fórmula: como filtro de candidatos no rinde (1.4×). Como anotación de
  fragmentos por subfórmula sí tiene respaldo (3.2, 3.6).
- Capa 2, derivados dirigidos: sigue siendo razonable, con dos condiciones nuevas:
  inserción por probabilidad calibrada y un discriminador de posición. La simulación de
  clase 3 por borrado sobreestima ~3×.
- "Usar siempre los 25" (`COMPETITION.md`): sí, pero con candidatos reales. Los puestos
  16–25 valen poco; no gastar diseño ahí.
- "Solo CPU": se puede sostener con la biblioteca in silico precalculada. Entrenar o
  afinar modelos sí necesita GPU fuera de la corrida.
- Fusionar frente a consultar por espectro (IDEAS 5): para la búsqueda de análogos,
  consultar por espectro y quedarse con el máximo por estructura; para modelos, la entrada
  con la que se entrenaron.

## 6. Riesgos transversales

- **Elegibilidad.** Nada entrenado con NIST. DreaMS y el atlas de ICEBERG siguen sin
  respuesta. Ver `RESOURCES.md`.
- **Fuga de ids.** No construir nada sobre ella; el pelotón de 0.418 puede caer.
- **Sobreajuste al leaderboard público.** 130 moléculas. Las constantes públicas se
  eligieron con diferencias menores que el ruido.
- **Tiempo.** Quedan diez semanas. A está descrita de punta a punta en notebooks
  públicos; B exige montar un modelo directo; C y D son investigación.

