# 03 · Preprocesamiento de la lista m/z – intensidad

Qué hacer con los dos arreglos `ms2_mzs` y `ms2_normalized_intensities` antes de
comparar, y qué dice la literatura de cada decisión. El orden es el del pipeline.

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
| ICEBERG / GLACIER | predicen fragmentos con fórmula; comparan en bins de 0.1 o 0.01 Da con distancia coseno | MassSpecGym (pesos permitidos) |

Regla común: ninguno de los modelos fuertes usa el m/z como un escalar crudo ni bins
de 1 Da. O lo expanden en frecuencias, o lo convierten en fórmula.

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
