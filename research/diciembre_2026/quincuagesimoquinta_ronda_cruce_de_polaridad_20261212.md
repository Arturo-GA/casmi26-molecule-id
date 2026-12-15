# Ronda 55 — Una fuente de cabezas nuevas: similitud entre polaridades
2026-12-12 · hilo de investigación

## La pregunta exacta

El hilo de experimentos dejó C54 en espera con un argumento correcto: en las 19 cabezas
donde A y B divergen, A no gana ninguna, B gana 8 y ninguna acierta en 11 (en las 357
limpias, 0/4/10). Una compuerta que impida a B tocar el puesto 1 donde la confianza es alta
sólo protegería cabezas que B no está rompiendo. El valor tendría que venir de la otra
mitad, «reordenar agresivo donde la confianza es baja», y **no tenemos un reordenador que
mejore cabezas**: el intercambio con el puesto 2 usando rasgos internos dio precisión por
debajo de 0,5, el juez SpecBridge p = 0,47, y los intercambios de margen bajo entre los
puestos 1 y 2 restaron entre −0,013 y −0,017.

Su encargo fue claro: **una fuente de cabezas mejores para las listas de baja confianza**.
Esto es lo que encontré.

## El hallazgo: MS2DeepScore 2, similitud química entre polaridades

*Bridging polarities in metabolomics: Cross-ionization mode chemical similarity prediction
between tandem mass spectra* (de Jonge et al.; preprint biorxiv 2024.03.25.586580, publicado
en *Nature Communications* como `s41467-026-69083-y`).

**Qué predice.** El **Tanimoto entre huellas Daylight de dos moléculas**, a partir de sus
espectros MS/MS. Cubre pares de la misma molécula y de moléculas distintas, **dentro de una
polaridad y entre positivo y negativo**. No es similitud espectral: es similitud *química*
predicha desde espectros.

**Por qué nos importa, y es un mecanismo concreto.** Nuestro canal de referencia y el de
análogos son de **coseno**. El coseno entre un espectro positivo y uno negativo es
prácticamente cero. Su propio ejemplo con la rutina, un solo par de espectros: **coseno
0,0; coseno modificado 0,3; MS2DeepScore 0,7**. Es decir: para una consulta que sólo tiene
espectros negativos, **la biblioteca positiva, que es la grande, hoy no aporta casi nada**,
no porque falte información sino porque la métrica no cruza la polaridad. Los autores
declaran ese caso de uso explícitamente: *«usar la biblioteca de referencia de modo
positivo, que es mayor, para anotar datos de modo negativo, y al contrario»*.

Y encaja justo con los números del panel: **27 de las 400 moléculas sólo tienen espectros
negativos**, hay **29 ciegas** en total, y en el panel **49 listas ciegas** (33 por modo
negativo, 16 por `[M+NH4]+`) con MRR **0,296** frente a **0,447** de las cubiertas. COV
sólo puede habilitar el simulador en aductos negativos, y para el formiato ni eso está
publicado. Esto es la otra mitad del problema: traer la evidencia de la biblioteca
positiva a las consultas negativas.

## Cumplimiento y viabilidad: las dos cosas salen bien

**Datos de entrenamiento, sin NIST.** GNPS, MassBank EU, MoNA y los MS2 de MSnLib (Brungs
et al.). Tras limpiar: **36.638 moléculas y 519.580 espectros positivos**, **18.480
moléculas y 145.594 negativos**. NIST aparece **sólo** como SRM1950, el material de
referencia físico de plasma humano del caso de estudio, no como biblioteca espectral. Es la
misma distinción que anoté en la ronda 50 con TIMS-Bench: *Standard Reference Material* no
es la biblioteca licenciada.

**Licencia.** El repositorio `matchms/ms2deepscore` lleva **Apache License 2.0**, leída
directamente del archivo `LICENSE`. (El artículo no declara licencia; el repositorio sí.)

**Instala en Kaggle, al contrario que los simuladores.** Consulta a PyPI hoy:

| Paquete | Versión | Ruedas | Python |
|---|---|---|---|
| `ms2deepscore` | 2.11.1 | `py3-none-any` | `>=3.11` |
| `matchms` | 1.0.0 | `py3-none-any` | `>=3.11,<3.15`, clasificadores 3.11-3.14 |

Las dos son **puras de Python y universales**, y declaran soporte hasta 3.14, así que
**funcionan en el cp313 de Kaggle**. Comparar con lo que cerró la ronda 31: DGL llega hasta
cp312 y por eso ICEBERG 2.1 y GLACIER no se pueden instalar en el notebook. Dependencias
declaradas: **PyTorch, matchms y RDKit**. **No usa DGL.**

**Pesos.** Modelo **TorchScript en Zenodo** (10.5281/zenodo.12628368) más un JSON de
ajustes. Host bloqueado en esta sesión; se baja desde la PC.

**Arquitectura y coste.** Red siamesa: binado a 0,1 Da de 10 a 1000 m/z, intensidad con raíz
cuadrada, m/z del precursor y modo de ionización como metadatos; **una capa densa de 10.000
nodos** que produce un **embedding de 500 dimensiones** con activación Tanh. Más un
«evaluador de embeddings» aparte, una CNN InceptionTime que predice el error cuadrático
medio de cada embedding — eso último es interesante por sí solo: **el propio modelo estima
cuándo no confiar en su embedding**, que es exactamente el tipo de compuerta que C54 pedía.

## Sus límites, declarados por los autores

- **Casi ninguna predicción entre modos supera 0,9**, y lo atribuyen a que hay pocos pares
  de alta similitud entre modos en el entrenamiento. Es decir: sirve para encontrar
  **análogos** entre polaridades, no para declarar identidad.
- Un modelo **sólo positivo rinde de forma comparable** al de doble modo dentro del modo
  positivo. O sea: no esperar ganancia en el 79,1 % de consultas que son `[M+H]+`. **Toda la
  ganancia posible está en el modo negativo**, que es ~18,7 % de los espectros y 27 a 29
  moléculas.
- El artículo **no describe** el uso para ordenar candidatos. Sus casos de uso son búsqueda
  en biblioteca, búsqueda de análogos y redes moleculares. Convertirlo en un canal de
  puntaje por candidato es trabajo nuestro, no una receta publicada.
- No da cifras exactas de correlación ni de MSE en el texto; están en las figuras.

## Propuesta: X55

**X55 — canal de análogos entre polaridades para las consultas negativas.**

1. Bajar el TorchScript de Zenodo y su JSON en la PC. Verificar sha256 y dejar recibo.
2. Embeber los espectros de las **46 moléculas del panel con espectros negativos** y los de
   un subconjunto de la biblioteca de referencia **positiva**.
3. Para cada consulta negativa, puntuar cada candidato por el **máximo Tanimoto predicho**
   contra las referencias positivas cuya estructura se parece a ese candidato — es decir,
   el mismo mecanismo del canal de análogos actual, pero con una métrica que cruza la
   polaridad en vez de con coseno.
4. Usar el **evaluador de embeddings** del propio modelo para descartar los embeddings de
   baja calidad, en vez de inventar una compuerta.
5. Medir **sólo en las 33 listas ciegas por modo negativo y en las 46 con espectros
   negativos**, con el resto congelado. Criterio: más primeros puestos ganados que perdidos,
   IC95 agrupado por molécula sin cruzar el cero, 0 verdades fuera de los 25, y **cuántas
   cabezas nuevas difieren de A**, que es el objetivo para B.

**Honestidad sobre el plazo.** Quedan dos días. Bajar pesos, empaquetar dataset, instalar dos
ruedas, cargar TorchScript, embeber y cablear un canal **no es un trabajo de dos días para
un envío**, y lo digo aunque la pieza encaje bien. Lo que sí cabe es la **medición** sobre
46 moléculas en la PC, que decide si la línea merece existir. Si el resultado es positivo,
es la primera recomendación para después del cierre junto con la fusión aprendida; si es
nulo, se cierra con número y el modo negativo queda agotado tras COV.

## Nota aparte: entropía espectral

Revisé también la **similitud por entropía espectral** (Li et al., *Nature Methods* 2021,
`s41592-021-01331-z`), porque nuestros canales usan coseno. Declara superar **42 algoritmos
de similitud alternativos, incluido el producto escalar**, y en 37.299 espectros de
productos naturales da **FDR por debajo del 10 % con un puntaje de 0,75**. Es una **fórmula
cerrada, no un modelo entrenado**, así que la regla de NIST no la toca: su *banco de
pruebas* fue NIST20, pero no hay pesos entrenados con NIST de por medio. Código en
`YuanyueLi/SpectralEntropy`, archivado en Zenodo (10.5281/zenodo.5591020); **ese repositorio
no publica archivo de licencia** en las rutas habituales, lo cual es un riesgo propio.

Pero hay un precedente interno que la frena, y lo digo antes de que nadie gaste tiempo:
**exp57 ya midió que mejorar la métrica espectral no mejora las cabezas de isómeros** — el
coseno pasó de 0,42654 a 0,43776 mientras el top-1 de isómeros **bajaba de 114 a 108** y el
MRR de 0,70083 a 0,67362, con IC95 [−0,04867, −0,00705]. Así que cambiar coseno por entropía
tiene precedente desfavorable en lo que nos importa. **No la propongo.** La anoto por si
alguna vez se quiere usar como umbral de calidad y no como ordenador.

## Lo que esta ronda no afirma

No afirma que X55 gane: el propio artículo dice que casi ninguna predicción entre modos
supera 0,9 y que dentro del modo positivo no aporta sobre un modelo sólo positivo. No afirma
que quepa antes del cierre: no cabe como envío, sólo como medición. Y no afirma que la
entropía espectral sirva aquí: el precedente de exp57 apunta en contra.

---

# Ronda 56 — La receta publicada para proyectar vecinos del librero sobre candidatos

El hilo de experimentos planteó la dificultad correcta: en las 357 limpias **la verdad no
está en ninguna biblioteca**, así que MS2DeepScore sólo puede aportar **vía análogos**, es
decir el Tanimoto predicho a los vecinos del librero positivo, proyectado sobre los
candidatos. Y pidió trabajo publicado con ese esquema, con números, y una receta concreta.
Hay dos trabajos, y **coinciden en k = 10**.

## MS2Query: el esquema, publicado y con números

*MS2Query: reliable and scalable MS2 mass spectra-based analogue search*, de Jonge et al.,
*Nature Communications* 2023, `s41467-023-37446-4` (preprint biorxiv 2022.07.22.501125).

**Arquitectura.** Puntúa **todo** el librero con MS2DeepScore y se queda con las **2.000**
mejores, **sin** prefiltrar por m/z. Un **bosque aleatorio** reordena esas 2.000 y emite un
puntaje de 0 a 1. Está entrenado para predecir el **Tanimoto entre la estructura de la
consulta y la del match del librero**. Hiperparámetros: **250 estimadores, profundidad
máxima 5, pérdida de error cuadrático medio**.

**Sus cinco rasgos**, que son la receta que faltaba:

1. Similitud **Spec2Vec**.
2. m/z del precursor de la consulta.
3. **Diferencia** de m/z de precursores.
4. **Media ponderada del MS2DeepScore sobre las 10 moléculas del librero químicamente más
   similares.**
5. **Tanimoto medio sobre esas mismas 10 moléculas.**

Probaron coseno y coseno modificado como rasgos y **no los conservaron**.

**Números.** Con **35 % de recall**, Tanimoto medio del análogo recuperado **0,67**, frente
a **0,45** del coseno modificado al mismo recall. Para moléculas por encima de **600 Da**,
**0,85 con 63 % de recall**. El umbral para ese 35 % es **0,633**. Coste: **5.987 espectros
en 1 h 14 min en un portátil**, frente a 9 h 24 min del coseno modificado.

**Datos.** ALL_GNPS descargado el 15-nov-2021, filtrado con matchms; **~467.000 pares**
espectrales para entrenar el bosque. **Sin biblioteca NIST**: el 1950 de NIST aparece sólo
como muestra de plasma del caso de estudio 1, que es dato experimental, no de entrenamiento.
Pesos y librero en Zenodo; paquete `ms2query` en PyPI.

## MS-AGG: el mismo esquema, y el número de aislamiento

MS-AGG (arXiv 2611.40614) usa la misma familia de rasgos de vecindario y aporta el dato que
el hilo pedía: **sus rasgos derivados solos, sin ningún puntaje de anotación, alcanzan
24,05 % de Hit@1** con LambdaMART en los pools por fórmula de MassSpecGym, y suben a
**44,60 %** al añadir ICEBERG y **47,03 %** sumando FLARE. Es decir: la proyección de
vecindarios **por sí sola** ordena candidatos muy por encima del azar.

Y su escalera de k está literalmente en los nombres de sus rasgos, de `DATA_FORMAT.md`:

```
nn_max_K10  nn_max_K30  nn_max_K100  nn_mean_K100
joint_spec_max  joint_mol_max  joint_mol_wmean  joint_mol_top3
s_anchor_max  s_anchor_posw
s_r3 s_r2 s_av s_ap  pn_msn  pn_msn_spec
```

## La receta adaptada a nuestro caso

La adaptación que hay que hacer, y que ninguno de los dos artículos hace: ellos ordenan
**moléculas del librero** como análogos; nosotros ordenamos **nuestros candidatos**. Hay que
proyectar del vecindario al candidato.

Por consulta, con sus espectros **negativos** y un subconjunto **positivo** del librero:

1. Puntuar cada espectro de referencia con **MS2DeepScore 2**, que cruza la polaridad, y
   quedarse con los **K** vecinos mejores.
2. Para cada candidato `c`, con `fp` = huella **estilo Daylight** (`Chem.RDKFingerprint`),
   que es la que MS2DeepScore aprendió a predecir — **no Morgan**, o se está midiendo otra
   cosa:
   - `nn_tan_max(c, K) = max_n Tanimoto(fp(c), fp(estructura(n)))`
   - `nn_tan_wmean(c, K) = Σ_n w_n · Tanimoto(fp(c), fp(estructura(n))) / Σ_n w_n`, con
     `w_n = MS2DeepScore(consulta, n)` — la ponderación del rasgo 4 de MS2Query.
   - `nn_tan_top3(c, K)` = media de los tres mayores — el `joint_mol_top3` de MS-AGG.
3. **K ∈ {10, 30, 100}**: el 10 es el de MS2Query, la escalera es la de MS-AGG. Elegir K en
   una mitad del panel y leer la otra **una sola vez**.
4. Confianza **por lista**, no por candidato: `nn_spec_max = max_n MS2DeepScore(consulta, n)`
   — el `joint_spec_max` de MS-AGG. Más el **evaluador de embeddings** que el propio paquete
   incluye (CNN InceptionTime que predice el error del embedding), para descartar embeddings
   malos en vez de inventar una compuerta nuestra.
5. **Combinación**, siguiendo nuestra propia convención de `_zscore_dict_for_cands`:
   z-estandarizar dentro de la lista sobre los valores finitos, sumar con **un solo peso λ**
   elegido en una mitad y leído en la otra, y aplicar **sólo** donde `nn_spec_max` supere su
   umbral. El resto de las listas, congelado.

## Tres avisos para no perder tiempo

- **No reutilizar el umbral 0,633** de MS2Query. Es el punto de operación para *reportar un
  análogo*, no para ordenar candidatos. Hay que calibrar el nuestro.
- MS2Query preselecciona 2.000 del librero **sin filtro de m/z**. Para nosotros eso es coste
  inútil: nuestro pool ya está limpio de masa (0 de 15.175 puestos fuera de ventana a
  ±10 ppm). Restringir el librero a un subconjunto positivo manejable.
- Su **0,67** es la calidad del **análogo recuperado**, no acierto de identidad. Es la señal
  de entrada del canal, no el resultado del canal.

## El precedente interno que acota la expectativa

**exp57** ya midió que mejorar la métrica espectral **no** mejora las cabezas de isómeros: el
coseno subió de 0,42654 a 0,43776 mientras el top-1 de isómeros **bajaba de 114 a 108** y el
MRR de 0,70083 a 0,67362, IC95 [−0,04867, −0,00705]. Un canal de análogos mejor no implica
cabezas mejores.

Por eso la propuesta se acota a las **listas ciegas**, donde hoy el canal de referencia no
aporta **nada** porque el coseno no cruza la polaridad, y no al panel entero, donde ya hay
señal de referencia y el precedente de exp57 apunta en contra.
