# Estado del arte público (corte: 4-oct-2026)

Qué hacen los notebooks públicos, cuánto vale cada pieza según sus autores y dónde están
sus puntos débiles. Fuentes: los notebooks guardados en `refs/` (leídos completos) y el
notebook público `imranarif536/casmi26-v44-pairtail-locked-top1` (leído en Kaggle el
4-oct), que resume todo el linaje. Las cifras son las que reportan los autores.

Desde `RESEARCH.md` (17-sep) el techo público pasó de 0.339 a 0.405 sin fuga (0.417 con
la fuga de `molecule_id`, ver `FORUM.md` §7). Lo que cambió: canal de PubChem aislado,
generación de candidatos para clase 3, 160 features, y reordenamiento con modelos
molécula → espectro (ICEBERG y GLACIER).

## 1. Linaje y valor de cada palanca

Según el resumen que trae el propio notebook v44:

| # | Notebook | Qué aportó | LB |
|---|---|---|---|
| 1 | prvsiyan, Analog Propagation V10 | librería + análogos + MetFrag-lite + FPNet; 25 features | 0.335 |
| 2 | haideptry, 4-Channel V17 | 31 features, `f·z` | 0.339 |
| 3 | megayak, Two Rankers One Engine | librería con desplazamiento de aducto, mezcla de dos rankers 0.65/0.35; negativo honesto con DreaMS | 0.337 |
| 4 | Jiachen Li, Next Direct W088 | barrido `w_pv = 0.88`; autopsia de tres trampas (cap, dedup, fuga de FPNet) | 0.341 |
| 5 | Дмитрий Глуздов, From Spectra to Structures | recuperación + generación para clase 3, 160 features, 4 boosters LightGBM, canal PubChem aislado, ICEBERG + GLACIER | 0.373 |
| 6 | Ahmed Berat Özer, v4m | FPNet `fpnet_full1`, entrenado con todos los folds de train | +0.013 |
| 7 | Seyit Kaan Gunes, e5c | fusión de dos motores; BIO (ChEBI + LIPID MAPS) y AFIX (masa desde la fórmula) | 0.386 |
| 8 | Seyit Kaan Gunes, v4n | `fpnet_full1` + pesos de ICEBERG/GLACIER en 1.0 + doble reordenamiento directo | 0.399 |
| 9 | BobtheBot369, V10 Apex | prior de popularidad (μ = 0.15) como desempate | 0.401 |
| 10 | Matterhorn3838 | filtro: GLACIER solo en moléculas con espectro `[M+H]+` | 0.405 |

Desglose de la subida de 0.373 a 0.405 según ese resumen: pesos de los términos directos
a 1.0, +0.007; fusión de dos motores, +0.008; `fpnet_full1` y pesos en 1.0, +0.013; prior
de popularidad, +0.002; filtro `[M+H]+` de GLACIER, +0.004. El autor observa que cada paso
es una palanca pequeña e independiente y que la única grande es un modelo reentrenado.

Lo que ese autor propone probar después (sus estimaciones, sin medir): subir el peso del
prior de popularidad de 0.15 a 0.30; activar FIORA como tercer término directo; ampliar
el presupuesto de GLACIER; entrenar un FPNet propio con train + enveda-180 (2–3 h de GPU,
+0.005 a +0.010).

Casi todos los pasos son menores que el ruido del leaderboard público (±0.016 de error
estándar entre dos envíos). El orden de magnitud del conjunto es creíble; el valor
individual de cada palanca no.

## 2. La base: prvsiyan (leído completo, `refs/prvsiyan_*`)

Es el trabajo mejor documentado y casi todo lo demás lo hereda. Progresión que reporta:
librería sola 0.151 → +análogos y ranker calibrado 0.233 → +peso de clase calibrado
contra el leaderboard 0.245 → +fragmentación in silico 0.266 → +modelo espectro → huella
0.299 → +modelo con espectros fusionados y ranker promediado por semillas 0.335.

**Canales y su valor en su simulación de clase 2** (250 productos naturales con todos
sus espectros retirados):

| Canal | MRR@25 clase 2 |
|---|---|
| orden aleatorio | 0.138 |
| por error de masa | 0.164 |
| fragmentación in silico sola | 0.259 |
| modelo de huella solo | 0.468 (0.517 tras entrenar más) |
| propagación de análogos sola | 0.521 |
| análogos + fragmentación (mezcla fija) | 0.545 |
| análogos + modelo | 0.567 |
| los cuatro con el ranker calibrado | 0.612–0.63 |

La correlación entre fragmentación y análogos sobre las estructuras verdaderas es 0.058:
por eso suman.

**Constantes con su medición:**

- Ventana de candidatos: recall de la ventana 0.972 a 5 ppm, 0.992 a 7 y 8.5, 1.000 a
  10 ppm. 10 ppm es la menor que no pierde nada. Con el ranker completo: 8.5 → 0.361 de LB
  predicho, 10 → 0.371, 12 → 0.363. Mucho más ancha sí daña (±20: 0.509, ±30: 0.500).
  Mediana de 52–56 candidatos, máximo 401. Error de precursor en timsTOF < 9 ppm con
  sesgo de +1.4 ppm.
- Análogos: ventana ±200 Da (±400 no aporta: 0.520 frente a 0.521); plano por encima de 80
  análogos; `sim^p` con p = 1 → 0.498, p = 3 → 0.521, p = 4 → 0.525.
- Un espectro representativo por estructura (el de más picos) para la búsqueda de
  análogos: con tres por estructura baja de 0.52 a 0.49, porque los espectros extra
  también suben el máximo de estructuras irrelevantes.
- Limpieza: piso de 0.2 %, top-256 picos, tolerancia 0.01 Da, intensidad lineal con
  ponderación de entropía mejor que raíz (clase 1: 0.919 frente a 0.895).
- Huella: ECFP4(4096) ‖ ECFP6(4096) ‖ RDKitFP(2048) ‖ MACCS(167), reducida a los 6 930
  bits con frecuencia entre 0.5 % y 99.5 % en train.
- Ranker: `HistGradientBoostingClassifier` puntual, entrenado sobre una simulación de
  clase 1 y otra de clase 2 mezcladas con peso `W1`. Profundidad 10 (d6 0.3530, d8 0.3581,
  d10 0.3603 de LB predicho), 500 iteraciones, lr 0.03, 3 priors × 3 semillas.

**El peso de clase `W1` es la constante de más palanca.** No es la proporción de clase 1:
es el valor relativo de cada clase en el leaderboard, descontando la clase 2 por el recall
del pool. Resolviendo dos lecturas (librería sola 0.151 con MRR₁ 0.93 → A = 0.162; ranker
completo 0.233 con MRR₁ 0.73 → B = 0.22) sale W1 ≈ 0.42. Barrido: 0.30 → 0.3725, 0.40 →
0.3743, **0.45 → 0.3811**, 0.50 → 0.3772, 0.60 → 0.3619. El óptimo se movió cuando mejoró
un canal: hay que volver a barrer `W1` y la profundidad cada vez que cambia un canal.
Promediar priors anchos (0.30 y 0.60) dejó de ayudar: solo conviene promediar dentro de
una meseta estrecha (0.40, 0.45, 0.50).

**Combinar a mano falla:** sumar la similitud de librería con peso fijo baja la clase 2 de
0.52 a 0.27, porque para una molécula de clase 2 todo hit de librería es un isómero
equivocado de la misma masa. Una mezcla simple de z-scores de los cuatro canales da 0.606
frente a 0.620 del GBM.

**El modelo espectro → huella (FPNet):**

- Tokens: un token global (m/z del precursor con embedding sinusoidal log-espaciado,
  energía/100, modo, log del precursor, embedding de aducto y de familia de instrumento)
  más un token por pico (embedding sinusoidal del m/z, embedding sinusoidal de la pérdida
  neutra `precursor − m/z`, intensidad). 6 capas, d = 512, 8 cabezas. Salida: CLS
  concatenado con la media de los picos → MLP → 6 930 logits.
- Picos: hasta 128; piso de 0.1 %; como mucho 8 por ventana de 50 Da antes del top-N
  global (conserva fragmentos de masa baja); intensidad raíz; se descarta lo que supera
  precursor + 1.5.
- Objetivo: BCE sobre los bits más entropía cruzada sobre `f·z` contra 63 señuelos
  muestreados de la **misma ventana de ±10 ppm** (los rivales reales de inferencia).
  `f·z` es la log-verosimilitud de Bayes de los bits salvo una constante igual para todos
  los candidatos, así que rankear es un producto punto con los logits crudos.
- Trampa numérica: `f·z` con ~800 bits activos desborda fp16; calcular en fp32 y centrar
  por ejemplo, `(raw − media) / sqrt(nbits)`.
- Memoriza rápido (276k estructuras): el top-1 con negativos duros en validación sube a
  0.457 en el paso 12k y decae a 0.127 en el 69k mientras la pérdida de entrenamiento
  sigue bajando. Guardar el mejor checkpoint por validación, no el último.
- Aumentación (descarte de hasta 30 % de picos, ruido de intensidad, ruido de ±5 ppm en
  m/z): pico de 0.457 a 0.467 y más tarde.
- Fusión de espectros en entrenamiento (`merge_p = 0.6`: 2 a 4 espectros de la misma
  estructura en una sola lista de picos) para imitar el test. Cada modelo gana solo con la
  distribución de entrada con la que se entrenó:

  | | alimentado por espectro | alimentado con lista fusionada |
  |---|---|---|
  | entrenado con espectros sueltos | **0.4799** | 0.4597 |
  | entrenado con fusionados | 0.4687 | **0.4896** |

  Usar cada uno bien y promediar: 0.4904.

**La trampa que le costó un puesto.** El conjunto de parada temprana del modelo de huella
era de la misma distribución (librerías de productos naturales) que su validación de clase
2. El checkpoint posterior validaba mejor (+0.027) y puntuó peor (0.311 frente a 0.335).
Optimismo de la validación local: 4 % con el checkpoint temprano, 20 % con el tardío.
Reglas que deja: no elegir checkpoint sobre la misma distribución con la que se evalúa
(usar un tercer split de otra librería o familia de instrumento); desconfiar del mejor
número local; reajustar el ranker contra el canal que se va a enviar.

**El tope de candidatos, un bug de recall que la validación no ve.** Varios forks recortan
la lista a 80 con `library_sim·100 − |Δmasa|`. Una molécula de clase 2 tiene similitud de
librería cero por definición, así que su orden colapsa a la cercanía de masa dentro de una
ventana que ya se eligió por masa: casi azar.

| tope | retención clase 1 | retención clase 2 |
|---|---|---|
| ninguno | 0.992 | 0.992 |
| 400 por masa | 0.992 | 0.992 |
| 200 por masa | 0.992 | 0.952 |
| 80 por `f·z` | 0.992 | 0.900 |
| 80 por masa | 0.992 | **0.752** |

Con el ranker completo: sin tope 0.789 de clase 2 y 0.363 de LB predicho; tope 80 por masa
0.603 y 0.308. En el leaderboard real: 0.335 → 0.282. La clase 1 queda intacta en todos
los casos, por eso el bug pasa desapercibido. Además las features relativas al conjunto
(rango normalizado, z-score) cambian de escala si el conjunto se recorta solo en
inferencia. Regla general: toda poda basada en una feature que por construcción falta en
una clase borra esa clase; medir retención por clase, no MRR agregado.

**Dos fugas al construir el holdout.** Retirar los espectros de una estructura quita
evidencia, no pertenencia: la respuesta sigue siendo una estructura de train dentro del
pool. Darle al ranker `src` (train frente a solo-COCONUT) o `np_likeness` (NaN justo en
las de train) puntúa 0.94 en una tarea que honestamente da 0.55. Y la simulación de clase
1 debe retirar la librería de origen de la consulta, no solo su InChIKey, o recupera el
mismo espectro y da 1.000.

**Callejones sin salida medidos por ese autor:**

| Idea | Resultado |
|---|---|
| Añadir isómeros de PubChem al pool | clase 2 de 0.52 a 0.35; con el ranker de cuatro canales, de 0.73 a 0.38 (top-25), 0.33 (top-100), 0.34 (top-500) |
| Solo los 10 mejores isómeros de PubChem | 0.337: igual de malo |
| Huella de consenso suave promediada sobre análogos | 0.43 frente a 0.52 del máximo sobre análogos |
| Normalizar la similitud de análogo por instrumento | 0.517 frente a 0.521 |
| Compuerta para detectar "la respuesta no está en el pool" | AUC 0.627, demasiado débil para enrutar |
| Promediar logits de modelos entrenados por separado | mejor individual 0.5173; promedios 0.5170, 0.5026, 0.5102 (cada red aprende su propia escala de logits) |
| Aumentación en inferencia (vista por espectro + vista fusionada) | 0.509 frente a 0.516 de la vista con la que se entrenó |
| Reponderar análogos según su ajuste a la huella predicha | 0.521 → 0.512 |
| Predicción explícita de fórmula | solo reduce candidatos 1.4×; 72 % de los candidatos de la ventana ya comparten la fórmula verdadera |
| ChEBI + LIPID MAPS | +8.8 % de candidatos, +7–19 % de cobertura, −0.026 de dilución; en el leaderboard 0.299 → 0.295, dentro del ruido: no resuelto |
| Prior de NP-likeness | 0.037, peor que el azar |
| Más análogos, ventana de análogos más ancha | plano |

Por qué PubChem diluye, según su análisis: el Tanimoto contra análogos lo maximizan los
candidatos casi duplicados de los análogos, mientras que la molécula verdadera suele ser
un *derivado* (Tanimoto mediano 0.83 con su mejor análogo, casi siempre a ±CH₂ o ±O).
COCONUT funciona porque no trae esos casi-duplicados. Añadir PubChem solo compensa si
`g > 0.35·ρ / (1 − ρ)`, con ρ el recall actual del pool y g el MRR logrado en las
moléculas que el pool no cubre; con ρ ≈ 0.6 exige g > 0.52.

Su problema abierto: ~57 % de las verdaderas está a una o dos transformaciones
biosintéticas comunes de su mejor análogo. Los isómeros de posición dan conjuntos de masas
de fragmento distintos, así que la fragmentación in silico es el canal con posibilidad de
separarlos.

Aritmética del techo: `LB = A·c₁ + B·c₂` con A = f₁ ≈ 0.162 y B = f₂·recall. B ajustado
derivó de 0.20 a 0.233 a 0.271 a medida que mejoraba el ranker, es decir, su holdout de
clase 2 es más difícil que la clase 2 del test y las mejoras reales rinden más en el
leaderboard que en validación. Techo de ese pool con ranking perfecto: A + B ≈ 0.43.

## 3. Lo que añadió el linaje 0.373 → 0.405 (notebook v44)

**Motor "v4":** 160 features en cinco familias (`derivation`, `frag2`, `analog_struct`,
`model_views`, `fragnet`), 4 boosters de LightGBM, top-60 por molécula. El motor genera
candidatos para clase 3 (marcados `|gen`). Un segundo motor (prvsiyan + megayak) corre en
paralelo con ChEBI + LIPID MAPS (62 744 estructuras nuevas, pool de 774 943) y masa neutra
tomada de la fórmula en vez del precursor. Sus rankers: 4 GBM sobre 399 790 filas × 51
features y un LambdaRank por pares (2 modelos, 39 features) que, a juzgar por el nombre
de su compuerta (`top1_locked_pair_tail`), reordena la cola dejando fijo el primer puesto.

**Canal de PubChem aislado, en dos pasadas:**

1. Logits `z` del FPNet para la molécula.
2. Ventana de PubChem de ±10 ppm sin submuestreo.
3. Pasada 1: `f·z` parcial solo sobre el bloque ECFP4 → top 5 000.
4. Pasada 2: `f·z` completo → orden descendente.
5. Se recorre el orden calculando la clave de la métrica y saltando lo que ya está en el
   pool principal → 25 candidatos solo-PubChem.
6. Se guarda el mejor `f·z` de PubChem y el mejor del pool principal para la compuerta.

**Inserción por ranuras fijas con compuerta:**

- Si la mejor similitud de librería ≥ 0.9: no se toca la lista.
- Si `f·z` del mejor de PubChem supera al mejor del pool por más de 600: ranuras 2, 4, 6,
  8, 10.
- Si no: ranuras 4, 8, 12, 16, 20.

Los candidatos de PubChem nunca ocupan el puesto 1.

**Cascada de modelos directos:** ICEBERG sobre los candidatos del motor, del segundo motor
y de PubChem (este último solo si la similitud de librería es < 0.9); GLACIER solo en
moléculas que tienen un espectro `[M+H]+`, porque según ese notebook los pesos públicos
de GLACIER se entrenaron solo con ese aducto. Puntaje final: `z(ranker) + 1.0·z(ICEBERG) +
1.0·z(GLACIER)`, con z-score dentro de cada molécula. Después, fusión por rango recíproco
entre los dos motores (peso 0.6 para el segundo, constante 3.0) y un segundo
reordenamiento directo sobre la lista fusionada.

**Prior de popularidad:** `final = z(score) + 0.15 · popularidad`, donde la popularidad
viene de la frecuencia de la estructura en identificadores de PubChem y LIPID MAPS; los
candidatos generados reciben 0. Sus autores lo describen como desempate (+0.002).

**Números operativos del log** (GPU T4 ×2, 2 h 15 min en total):

- ICEBERG: 40.6 predicciones por segundo en la T4. Presupuesto de 5 400 s en la corrida
  real; 26 156 candidatos para 400 moléculas en el archivo visible.
- GLACIER: presupuesto de 4 000 s; 366 de 400 moléculas del archivo visible tienen
  `[M+H]+`.
- Canal de PubChem: ~7.4 s por molécula.
- Construir la caché de espectros de train: ~80 s.

## 4. Errores comprobables en forks populares

Leyendo `refs/beraterolelk_*` (LB 0.336–0.341 según su título):

- Recorta a 80 candidatos conservando los hits de librería y rellenando por cercanía de
  masa. Es exactamente el bug de recall de la sección 2.
- La corrección del sesgo de +1.4 ppm está condicionada a `hasattr(sub, 'instrument')`; la
  columna se llama `instrument_type`, así que la corrección nunca se aplica.
- Rellena hasta 25 con `CCO`. Es un SMILES válido, así que no dispara el problema del
  relleno inválido, pero gasta puestos.
- Usa priors de clase anchos (0.30, 0.60), que el autor original ya midió como peores.

## 5. Puntos débiles del estado del arte público

Son observaciones nuestras sobre lo leído, no mediciones:

1. Los modelos directos se usan sin adaptar: pesos entrenados con MassSpecGym (sobre todo
   `[M+H]+` en Orbitrap y QTOF) aplicados a timsTOF con diez aductos y dos polaridades.
   GLACIER directamente se apaga fuera de `[M+H]+`. Nadie público los afinó con
   `train.parquet`, que sí tiene timsTOF, modo negativo y todos los aductos.
2. Los pesos de fusión son constantes puestas a mano (1.0, 0.6, ranuras fijas) y las
   diferencias que los eligieron están por debajo del ruido del leaderboard.
3. La inserción de PubChem es por ranuras, no por probabilidad calibrada. La compuerta es
   un umbral sobre una diferencia de `f·z` sin calibrar.
4. `fpnet_full1` vio todos los folds, incluido `enveda-np-examples`: cualquier validación
   local sobre esas estructuras con ese modelo está contaminada.
5. El ranker sigue siendo puntual y sus features son relativas a todo el conjunto de
   candidatos, no al grupo de la misma fórmula, que es donde se decide el 98 % de los
   errores.
6. Ningún notebook público reporta un codificador entrenado con espectros simulados del
   pool de candidatos ni un modelo directo con ajuste contrastivo contra isómeros.

Estos seis puntos son la base de `ARCHITECTURES.md`.
