# 03 · Preprocesamiento de la lista m/z – intensidad

Qué hacer con los dos arreglos `ms2_mzs` y `ms2_normalized_intensities` antes de
comparar, y qué dice la literatura de cada decisión. El orden es el del pipeline.

[`../PAPERS.md`](../PAPERS.md) §2 resume tres recetas de limpieza (Spectraverse,
Denoising Search, filtrado de ruido) y [`../ARCHITECTURES.md`](../ARCHITECTURES.md)
§3.2 fija la representación que usa el pipeline. Esta página añade lo que viene de
NIST y de los trabajos hechos sobre sus librerías: tolerancias, pesos, qué picos
ignorar y cómo se anotan.

Etiquetas: **[paper]**, **[código]**, **[foro]** (medido por otro participante),
**[lectura]** (inferencia nuestra, a validar).

## P1. El piso de intensidad es la decisión que más cambia la entrada

El 93 % de los picos del test está por debajo del 1 % del pico base **[foro]**. Según
dónde se ponga el piso, la consulta tiene 18, 52 o 230 picos. No hay consenso:

| Piso | Quién lo usa | Para qué |
|---|---|---|
| 1 % del pico base | Li et al. 2021 (entropía, sobre NIST20) **[paper]** | búsqueda de identidad |
| 0.2 % + top-256 | notebook de prvsiyan **[foro]** | canales de análogos y fragmentos |
| 0.1 % + top-4096 | Spectraverse **[paper]** | curación permisiva de librería |
| 5 % | habitual en redes moleculares (Dalla Valle et al. 2025) **[paper]** | redes |
| top 6 picos por ventana de 50 m/z | GNPS / librería de sospechosos (Bittremieux et al. 2023) **[paper]** | redes y análogos |
| top 16 picos | pre-búsqueda de NIST (Cooper et al. 2019) **[paper]** | indexado, no puntuación |

Dos resultados que parecen contradecirse y no lo hacen:

- En espectros experimentales ruidosos, el piso del 1 % es **insuficiente**: en un
  ensayo de dilución de 240 metabolitos, 164 compuestos no mejoraron nada con él
  (Kong et al. 2025, "Denoising Search") **[paper]**.
- En espectros de librería ya curados, quitar picos débiles **baja** la capacidad de
  separar compuestos (Spectraverse) **[paper]**.

Un tercer dato, de datos ToF como los nuestros: en espectros ToF de GNPS el corte
fijo óptimo fue 1–2 %; el 5 % habitual quita cerca de la mitad de los iones
estructuralmente plausibles y el 10 % destruye la red (Dalla Valle et al. 2025, vía
`../PAPERS.md` §2) **[paper]**.

Lectura: el piso no es un parámetro global. Va por canal y por lado.

- Identidad en librería: 1 % en la consulta (Li 2021).
- Análogos y explicación de fragmentos: piso bajo (0.1–0.2 %) más top-k, porque ahí
  los picos pequeños llevan la información de la parte modificada.
- Fórmula de fragmentos: piso bajo pero con filtro de ruido químico (P3).

## P2. Piso en cuentas absolutas (solo consulta) **[lectura]**

El test trae `base_peak_intensity`. `intensidad × base_peak_intensity` son cuentas del
detector. Un pico de 1–3 cuentas es ruido de disparo sea cual sea su intensidad
relativa. Probar un piso combinado: `rel ≥ r` **y** `cuentas ≥ c` (c entre 3 y 10).

No es aplicable a la librería: el 46 % de las filas de train no trae
`base_peak_intensity` y su presencia delata la fuente.

## P3. Ruido electrónico y ruido químico

Método de Kong et al. 2025 (Fiehn), desarrollado sobre Orbitrap **[paper]**:

- **Ruido electrónico**: en 230 000 espectros Orbitrap de NIST23, para más del 99.5 %
  de los iones había menos de cuatro iones con intensidad igual dentro de ±0.1 %. Si
  cuatro o más picos comparten intensidad, son ruido. A diferencia del piso relativo,
  esto no borra fragmentos reales débiles.
- **Ruido químico**: un fragmento es real si su masa exacta corresponde a una
  **subfórmula** de la fórmula del precursor (tolerancia 10 mDa), filtrando pérdidas
  imposibles con las Siete Reglas de Oro.
- Dos excepciones que hay que permitir: ~10 % de los espectros de moléculas pequeñas
  tiene fragmentos radicales aunque el precursor sea de electrón par, y ~1 % muestra
  adición de N₂ + H₂O en aromáticos sustituidos.
- Resultado: +0.14 de entropía de mediana, más de 700 espectros cruzaron el umbral de
  0.75, sin falsos negativos; los métodos alternativos (piso 1 %, DNL, MS-Reduce)
  apenas mejoraron o borraron iones reales.
- Aviso de los autores: está afinado para Orbitrap; otros analizadores requieren
  reajustar. Y no sirve para discriminar isómeros.

Para nosotros **[lectura]**: el ruido electrónico de un TOF no tiene la misma firma
(las intensidades son sumas de cuentas enteras, así que "intensidades iguales" es lo
normal entre picos de 1–2 cuentas: P2 hace ese trabajo). El filtro de **subfórmula**
sí se traslada tal cual, porque en esta competencia la fórmula es casi siempre
conocida dentro de cada grupo de candidatos: un pico que no es subfórmula de la
fórmula del candidato no puede apoyarlo. Ver [05](05-masa-aductos-formula.md).

Filtro por consenso (Dalla Valle et al. 2025) **[paper]**: quedarse con los iones
presentes en al menos el 70 % de los MS/MS repetidos del mismo precursor. Aquí no hay
réplicas exactas, pero un fragmento que aparece a 20 y a 40 eV es más creíble que uno
que aparece una sola vez.

## P4. El pico del precursor

- NIST excluye los picos a menos de **1.6 m/z** del precursor (Cooper 2019) **[paper]**.
  La guía de usuario de la librería NIST 20 recomienda fijar en 20 ppm la opción de
  ignorar picos alrededor del precursor, "porque cerca del precursor aparecen picos
  espurios con frecuencia".
- GNPS quita todo lo que esté a **±17 Da** del precursor (Bittremieux 2023) **[paper]**.
- Li 2021: excluir el precursor da mejor resultado en datos experimentales reales
  (26 falsos positivos frente a 50 del producto punto en metaboloma intestinal).
- En el test el precursor está presente solo en el 56 % de los espectros **[foro]**:
  no usarlo como pico con el que se cuenta.
- Lo que sí vale: su **intensidad relativa** como medida de cuánto se fragmentó la
  molécula (supervivencia del precursor a esa energía).

## P5. Picos por encima del precursor e isótopos

El test conserva picos hasta precursor + 2 Da. Medido por un equipo **[foro]** (hilo
[743254](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/743254)): la razón M+1/M0 en MS2 es casi insesgada cuando el precursor supera el 30 %
del pico base y la energía es baja, lo que da el número de carbonos con ±25 %; pero
solo es usable en ~41 % de las moléculas y añade +0.011 de MRR sobre la masa del
precursor. M+2 sale suprimido ~9× y no sirve. Prioridad baja.

## P6. Tolerancia de emparejamiento

| Tolerancia | Quién | Uso |
|---|---|---|
| 40 ppm en fragmentos, 20 ppm en precursor | NIST (Cooper 2019) | identidad |
| 0.01 m/z en fragmentos | guía de usuario de NIST 20, "para asegurar que los picos de masa baja se emparejen" | identidad e híbrida |
| ±0.5 m/z, fija | NIST para su librería de baja resolución | trampa de iones sin FT |
| 0.05 Da | Li 2021 | entropía |
| 0.02 Da | GNPS de alta resolución (Bittremieux 2023) | redes |
| 0.01 Da | notebooks públicos, este repo | todo |
| 0.005 Da | [foro] [743254](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/743254): +0.005 de MRR (t = 1.0) frente a 0.01 en MetFrag-lite | fragmentación in-silico |
| 10 mDa | Kong 2025 | subfórmulas |

Una tolerancia en ppm es más ancha arriba y más estrecha abajo que una en Da. A
m/z 100, 40 ppm son 0.004 Da; a m/z 800 son 0.032. La mayoría de los fragmentos
diagnósticos están por debajo de m/z 200, donde 0.01 Da equivale a 50–100 ppm.
Probar una tolerancia híbrida `max(0.005 Da, 20 ppm)` **[lectura]**.

Si se asignan fórmulas a fragmentos en modo positivo, restar ~0.5 mDa antes (desfase
de calibración, pendiente de confirmación del host).

## P7. Transformación de la intensidad

Convención `peso = intensidad^n × (m/z)^m`:

| Fuente | n | m | Contexto |
|---|---|---|---|
| Sokolow 1978 | 0.5 | 0.5 | EI |
| Stein & Scott 1994 | 0.6 | 3 | EI (NIST) |
| Horai 2010 (MassBank) | 0.5 | 2 | |
| Kim 2012 | 0.53 | 1.3 | |
| **NIST, búsqueda tándem de moléculas pequeñas** | **0.5** | **0** | Cooper 2019 |
| Li 2021 (entropía) | 0.25 + 0.25·S si S < 3; 1 si S ≥ 3 | 0 | S = entropía del espectro |
| Enveda (Engler Hart et al. 2024) | 0.25 | frecuencia^0.25 | ver abajo |

- En MS/MS, **el peso por m/z no ayuda**: NIST lo quitó (m = 0) y en el benchmark de
  Enveda (consultas GNPS contra NIST23) los pesos de Stein & Scott y de Horai quedaron
  **por debajo del coseno modificado sin pesos**; los mejores fueron Sokolow, los de
  Enveda y Kim **[paper]**.
- Propuesta de Enveda **[paper]** (firmada por David Healey, host de la competencia):
  `w = (I/I_max)^0.25 × f(m/z)^0.25`, donde `f` es el porcentaje de espectros de la
  librería que tiene un pico en ese m/z (redondeado a 1 decimal). Realza los picos
  pequeños y los m/z frecuentes. Para detectar pares estructuralmente parecidos
  (Tanimoto ≥ 0.7) con coseno modificado, el F1 pasó de 0.094 a 0.14, y el umbral
  óptimo bajó de 0.88 a 0.67.
- **Cuándo no pesar** (mismo paper): si el coseno modificado sin pesos ya da cerca
  de 1, si el espectro tiene pocos picos, o si un pico concentra más del 70 % de la
  intensidad. Ese último caso está sobrerrepresentado por **flavonoides glicosilados**:
  el enlace glicosídico se rompe y el esqueleto no, así que casi toda la señal es un
  pico; al realzar los picos pequeños que no coinciden, la similitud cae.
- La regla de Li 2021 hace lo mismo de forma adaptativa: solo eleva los picos pequeños
  cuando el espectro tiene poca entropía.
- Dos mediciones del foro en contra de la raíz cuadrada: intensidad lineal mejor que
  sqrt en la similitud de entropía ponderada (notebook de prvsiyan) y en MetFrag-lite
  (+0.017, t = 2.0, hilo [743254](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/743254)).

Lectura: no hay un exponente correcto. Probar por canal {1, 0.5, 0.25, regla de Li} y
dejar que el ranker reciba la similitud con y sin peso como dos features.

## P8. Normalización, centroidado y deduplicado de picos

- Li 2021: centroidar, quitar ruido, normalizar a suma 1 (la entropía lo necesita).
- Unir picos más cercanos que la tolerancia antes de comparar, sumando intensidades.
  Los espectros timsTOF de Enveda ya vienen centroidados (salto mínimo de 2 canales
  TOF) **[código]**; los fusionados pueden traer picos casi duplicados de energías
  distintas **[lectura]**.
- Spectraverse probó re-centroidar con varias ventanas y lo descartó (bajaba el AUROC).

## P9. Espectros con poca información

- matchms tiene un filtro "número mínimo de picos altos": muchos MS2 de librería casi
  no se fragmentaron (de Jonge et al. 2024) **[paper]**.
- MSnLib exige al menos 2 señales sobre el ruido **[paper]**.
- NIST baja la puntuación cuando coinciden pocos picos, "como haría un analista
  experimentado" (Cooper 2019): un match de 2 picos con coseno 0.99 no vale lo mismo
  que uno de 15. Dar al ranker el **número de picos emparejados** además del score.
- Li 2021: en espectros con entropía < 1 la tasa de falsos descubrimientos supera el
  23 %. En 37 299 espectros experimentales de productos naturales, una similitud de
  entropía ≥ 0.75 dio FDR < 10 %; el producto punto apenas bajaba del 15 % con 0.95.

## P10. Varias vistas de la misma molécula

- Los 1–16 espectros de una molécula son vistas complementarias (energía, aducto,
  polaridad), no réplicas. La decisión es por molécula.
- Buscar por espectro y agregar por estructura rinde más que fusionar todo antes de
  buscar (STRATEGY.md, capa 0). El modelo de huellas público lee hasta 16 espectros a
  la vez con su aducto, polaridad y energía **[foro]**.
- La búsqueda de análogos funciona mejor a baja energía (ver
  [04](04-busqueda-y-analogos.md)): dar más peso a la vista de 20 eV en ese canal y a
  las de 40–60 eV en iones diagnóstico pequeños.
- La consulta fusionada "20,40,60" se parece a la de 20 eV: no tratarla como un
  promedio de las tres.

## P11. Cómo codifican el espectro los modelos

| Modelo | Entrada | Datos de entrenamiento |
|---|---|---|
| DreaMS (Bushuiev et al.) | cada pico es un token (m/z, intensidad); m/z con features de Fourier (1 000 frecuencias bajas + 5 000 altas, resolución 10⁻⁴); el precursor se antepone como token con intensidad 1.1; se enmascara el 30 % de los m/z | GeMS (GNPS sin anotar) |
| MIST (Goldman et al.) | cada pico se anota con su fórmula; el modelo trabaja sobre fórmulas y pérdidas neutras | abierto / NIST según versión |
| FPNet (linaje público de Kaggle) | transformer sobre la lista de picos, hasta 16 espectros, con aducto, polaridad, precursor y energía | `train.parquet` |
| ICEBERG / GLACIER | predicen fragmentos con fórmula; comparan en bins de 0.1 o 0.01 Da con distancia coseno. Para rankear, ICEBERG usa similitud de entropía sobre los 20 picos más intensos con el precursor enmascarado (`../PAPERS.md` §5) | MassSpecGym (pesos permitidos) |
| GrAFF-MS (Enveda) | espectro normalizado a suma 1, tratado como distribución de probabilidad sobre un vocabulario fijo de 10 000 fórmulas; covariables: energía normalizada, tipo de precursor, modelo de instrumento, presencia de picos isotópicos | NIST-20 (no utilizable) |
| 3DMolMS | vector de bins de 0.2 Da hasta 1 500 (7 500 dimensiones); raíz cuadrada de la intensidad; energía convertida a NCE | NIST20 Q-TOF + Agilent (no utilizable) |
| NEIMS | un bin por m/z entero (espectros EI de masa unitaria) | NIST 17 EI |
| JESTR | bins de 1 Da hasta 1 000, log₁₀ de la intensidad (`../PAPERS.md` §4) | abierto |

Regla común: los modelos que mejor separan candidatos no usan el m/z como escalar
crudo ni bins anchos. O lo expanden en frecuencias, o lo convierten en fórmula. Los de
bins son los más simples y, en las comparaciones publicadas, quedan por debajo de los
que trabajan con fórmulas (MassFormer 20.4 % frente a 30.3 % de FraGNNet en NIST20 por
andamio; `../PAPERS.md` §5).

Un dato de esos modelos que conviene tener presente: predecir el modo negativo es más
difícil. 3DMolMS logra coseno 0.691 en `[M+H]+` y 0.478 en `[M-H]-` con los mismos
datos.

## P12. Comparar solo en el rango de m/z que ambos espectros cubren

La guía de NIST 20 **[paper]**: conviene fijar el m/z mínimo al menor valor que reporta
el instrumento (por defecto 50); si no se fija, la comparación empieza en el mayor de
los m/z mínimos de los dos espectros.

Para nosotros **[lectura]**: los espectros de train tienen rangos distintos. La trampa
de iones no retiene nada por debajo de ~1/3 del precursor, Spectraverse recorta a
m/z 10–1 000, y cada instrumento empieza a registrar en un m/z distinto. Un pico de la
consulta en m/z 60 no puede coincidir con una referencia que empieza en 100, y contarlo
como "no emparejado" penaliza a esa referencia sin motivo. Calcular la similitud sobre
la intersección de rangos, o dar al ranker la fracción de intensidad de la consulta
que cae fuera del rango de la referencia.

## P13. Anotar cada pico con una fórmula de un vocabulario fijo

GrAFF-MS, el modelo de predicción de espectros de Enveda entrenado con NIST-20 (Murphy
et al. 2023) **[paper]**, parte de una observación sobre los datos, no sobre el modelo:

- En el split de entrenamiento de NIST-20 hay 188 349 fórmulas distintas de ion
  producto y 351 165 de pérdida neutra. Un vocabulario de solo **10 000 fórmulas**
  (productos y pérdidas mezclados) explica el **98 % de las cuentas de iones** de
  estructuras no vistas. Lo llaman "dispersión de fórmulas".
- El vocabulario generaliza a CASMI 2016 y a GNPS, y mezclar productos y pérdidas
  explica más señal que usar solo unos u otros.
- La alternativa por bins tiene dos problemas: se pierde la fórmula del pico, y el
  error de medida hace que el mismo ion cruce el borde de un bin de un espectro a otro.
- NIST publica cada pico con sus hipótesis de fórmula, calculadas por descomposición
  de masa y verificadas por expertos. Eso es lo que hace posible entrenar así.

Para nosotros **[lectura]**: train trae `molecular_formula`, así que se puede
construir el mismo vocabulario sin NIST: asignar a cada pico de train la subfórmula de
su molécula más cercana en masa, contar, y quedarse con las ~10 000 más frecuentes de
productos y pérdidas. Usos:

- token de entrada para el modelo espectro → huella (es lo que hacen MIST, MVP y FLARE,
  `../PAPERS.md` §4);
- similitud a nivel de fórmula entre consulta y librería, inmune al desfase de 0.5 mDa
  y a la elección de tolerancia;
- features de pérdidas neutras con nombre.

Límite conocido: un pico de la consulta no tiene fórmula hasta que se elige un
candidato. Para la consulta hay que asignar contra el vocabulario por masa (ambiguo
por encima de m/z ~300) o por candidato.

## P14. Filtros de calidad de espectro que usan los modelos entrenados con NIST

| Filtro | Quién | Motivo |
|---|---|---|
| descartar espectros de menos de 5 picos | 3DMolMS (NIST20 Q-TOF + Agilent) | "típicamente no son fiables" |
| m/z en (0, 1 500] | 3DMolMS | casi nada por encima |
| solo `[M+H]+`, `[M-H]-`, `[M+Na]+`, `[M+H-H2O]+` | 3DMolMS | los tipos de precursor frecuentes |
| solo `[M+H]+` y `[M-H]-`, HCD Orbitrap, ≤ 1 000 Da, átomos C H N O P S F Cl Br I, sin glicanos ni péptidos | GrAFF-MS | definición de "molécula pequeña" |
| razón nº de picos / m/z del precursor entre los percentiles 10 y 90 de NIST-20 a esa energía | GrAFF-MS, al evaluar en GNPS | descartar espectros con densidad de picos anómala |
| energía desconocida → asumir 35 (GrAFF-MS) o 20 eV (3DMolMS, que la tenía en el 78 % de MoNA) | ambos | imputación por defecto |
| se descartan espectros con más del 50 % de la intensidad sin explicar por subfórmulas | MassSpecGym (`../PAPERS.md` §1) | ruido químico |

El filtro por densidad de picos es el más trasladable **[lectura]**: un espectro de
librería con muchos más picos de lo normal para su masa y su energía suele ser ruido
o una mezcla; uno con muchos menos, un espectro sin fragmentar.

## Resumen de reglas

- **P1.** Piso de intensidad por canal y por lado; nunca un único valor global.
- **P2.** Probar piso en cuentas absolutas para la consulta.
- **P3.** Filtrar picos por subfórmula de la fórmula del candidato, admitiendo radicales.
- **P4.** Excluir la zona del precursor de la similitud; usar su intensidad relativa
  como feature.
- **P5.** Isótopos en MS2: prioridad baja.
- **P6.** Tolerancia híbrida Da/ppm; 0.005 Da para fragmentación in-silico.
- **P7.** Probar exponentes 1, 0.5, 0.25 y la regla de Li; sin peso por m/z; no pesar
  espectros de un solo pico dominante.
- **P8.** Unir picos duplicados en los espectros fusionados.
- **P9.** Pasar al ranker el nº de picos emparejados y la entropía de la consulta.
- **P10.** Buscar por espectro, agregar por molécula, pesar por energía según el canal.
- **P11.** En modelos: m/z como frecuencias o como fórmula.
- **P12.** Similitud sobre el rango de m/z común a consulta y referencia.
- **P13.** Vocabulario fijo de ~10 000 fórmulas de producto y de pérdida, construido
  desde train.
- **P14.** Filtrar o bajar peso a espectros de librería con densidad de picos anómala
  o con menos de 5 picos.
