# Ronda 53 — Rescatar candidatos del pool, y el prior de popularidad
2026-12-12 · hilo de investigación · dos preguntas encargadas, con una autocorrección

## Parte 1 — Las 21 del pool por debajo del puesto 25

Dato nuevo del hilo de experimentos: en las **357 listas limpias**, **21** tienen la verdad
**dentro del pool recuperado pero por debajo del puesto 25**. Techo citado: hasta **+0,059**.

### Lo que dice la literatura: no hay receta

La fuente más cercana es el propio audit de dos etapas sobre MassSpecGym v1.5
(arXiv 2611.28096, *Reranking gains, candidate priors and spectrum dependence*). Reordena
listas de **top-20**, con repliegue a top-5, y **no hace ablación de profundidad**: no hay
comparación a top-50, top-100 ni pool completo, ni curvas de MRR por profundidad. Lo que sí
dice explícito es la obviedad que importa: *un reordenador sólo puede reordenar su lista
corta*, así que no puede recuperar una molécula ausente de ella. Su R@20 de etapa 1 va de
**91,0 %** a **62,0 %** según la configuración, pero eso mide alcance de recuperación, no
profundidad de reordenamiento.

Conclusión: **no existe un método publicado que resuelva esto**. La única palanca conocida
es ampliar la lista corta y reordenar más profundo, y es una decisión empírica, no un
algoritmo.

### La aritmética, que es lo que decide

El techo de +0,059 **supone que las 21 acaban en el puesto 1**. Verificado: 21 × 1,0 / 357 =
0,05882. Pero el valor real depende por completo de **dónde aterrizan**:

| Si las 21 acaban en el puesto… | ΔMRR |
|---|---|
| 1 | +0,0588 |
| 2 | +0,0294 |
| 3 | +0,0196 |
| 5 | +0,0118 |
| 10 | +0,0059 |
| 20 | +0,0029 |
| 25 | **+0,0024** |

Es decir: **meterlas en los 25 y nada más vale +0,0024**, que está por debajo del ruido de
0,014 de un puntaje público. Para que la línea pague hay que colocarlas en los **primeros
cinco puestos**, y eso exige que el reordenador las prefiera frente a rivales que hoy están
por encima. Es exactamente la tarea en la que se han estrellado esta semana las señales
internas, SpecBridge, los cuatro intentos con fragmentos y el prior de clase química.

Y ampliar la lista corta **no es gratis**: reordenar 50 o 100 candidatos en vez de 25 da al
modelo la oportunidad de hundir un puesto 1 que hoy es correcto. Medición ajena de la misma
familia: añadir 432 k estructuras de COCONUT al pool bajó el puntaje entre 0,11 y 0,13 por
más isómeros de la misma masa, mientras «modelo − azar» se mantenía plano.

### Propuesta medible, si se quiere cerrar con número

**D53 — barrido de profundidad de reordenamiento.** Para D ∈ {25, 40, 60, 100, pool
completo}, correr el reordenador final existente sobre el top-D y quedarse con los 25
mejores. Reportar ΔMRR con IC95 agrupado por molécula, puestos primeros ganados y perdidos,
**cuántas de las 21 entran en los 25 y en qué puesto**, y verdades que salen de los 25
(debe ser 0 si se conserva el orden de las que ya estaban). Si las 21 entran pero aterrizan
por detrás del puesto 10, la línea queda cerrada con dato: el techo alcanzable es ruido.

## Parte 2 — El prior de popularidad

### Autocorrección: me equivoqué con APRIOR

En la ronda 52 dije que «APRIOR sí está en el stack y la pregunta es si comparte la regla».
Eso conflactó dos cosas distintas. **APRIOR no es un prior de popularidad.** `cell_21.py`
lo declara: *Stage 8a: APRIOR Empirical Adduct-Pattern Prior*, un modelo de 300 árboles
entrenado con 60 000 filas, aplicado a los puestos 2-25, con `APRIOR_KEEP1=True` y
`APRIOR_PROTECT_LIB=0.90`. Es un prior de **patrón de aductos**, no de documentación.

### Lo que sí hace el stack enviado, y es correcto

La popularidad entra en dos sitios, y **ninguno usa relleno al mínimo**:

- `frozen_0465/cell_39.py:43`, el re-orden por popularidad del top-60:
  ```python
  f_ = z_ + POOLPOP_MU * np.where(isg_, 0.0, POOL_POP[np.maximum(pid_, 0)])
  ```
  `POOL_POP = pool_lsid + pool_lpmid`, es decir una suma de **log-conteos**. Un candidato
  generado recibe **0,0**, y un candidato sin registros vale 0 en esa escala **de verdad**:
  no es una imputación, es el valor correcto. Entra **aditivo y sin estandarizar**, así que
  la ausencia de registros **no se penaliza**, simplemente no cobra bono.
- `cell_14.py:33`: ante un fallo de lectura de la tabla, *«proceeding with neutral prior»*.

**Por tanto mi alarma de la ronda 52 no aplica al envío.** El `rerank()` con
`np.nanmin` que encontré está en `exp100/pod2/ana_pod.py`, un script de **análisis offline**.
Queda como aviso para quien reutilice ese script, no como defecto del stack.

### Lo que la literatura sí dice, y es más fuerte de lo que esperaba

*MassSpecGym in the Wild* (arXiv 2606.19624, ICML 2026) mide el sesgo de documentación con
un control ciego al espectro: ordenar los candidatos por el **orden de devolución por
defecto de la API PUG-REST de PubChem**, ignorando el espectro por completo, alcanza

> **49,98 % (48,72-51,20) de acierto en el puesto 1**, con 54,13 % en top-5 y 61,04 % en
> top-20.

Frente a **3,06 %** del azar y **40,31 %** de MIST 4M-aug. Es decir: en ese banco, **la
popularidad sola ordena mejor que un modelo espectral entrenado**.

Dos consecuencias, las dos honestas:

1. Explica por qué nuestro término de popularidad ayuda, y avisa de que **una parte de
   nuestro 0,532 es documentación y no destreza espectral**. No es trampa — el prior es
   legítimo y público — pero conviene saberlo al estimar cómo generalizará al conjunto
   privado.
2. Para el subconjunto de **clase 3** el término de popularidad es, en el mejor caso, ruido.
   Y la clase 3 es precisamente donde vive el conjunto privado.

Sobre el relleno de valores ausentes: **ninguno de los dos artículos lo discute**.
2606.19624 sólo menciona imputación para energías de colisión ausentes; 2611.28096 no
describe el tratamiento de candidatos sin valor de prior. La pregunta está **sin contestar
en la literatura**, así que sólo se cierra empíricamente.

Sus recomendaciones, que sí son aprovechables:
- Probar correlaciones espurias **enmascarando todos los espectros con un valor constante**
  y confirmando que el rendimiento se degrada. (Nosotros ya tenemos el equivalente: el
  control de espectro donante.)
- Usar señuelos emparejados por propiedades. Citan que Gupta y Skinnider llevaron una línea
  base ciega al espectro «de competitiva a casi azar» con esa técnica.
- Tratar el sesgo de orden como **una cuestión abierta de diseño de evaluación**.

### Propuesta medible, y es lo único nuevo que sale de esta ronda

**P53 — peso de popularidad condicionado a la novedad aparente.** No quitar la popularidad,
porque su ganancia está medida por todos. En vez de eso, **atenuarla sólo en las listas
donde la evidencia espectral dice que la respuesta es probablemente novedosa**.

El indicador ya existe en el stack, se calcula sin etiquetas y ya se usa como guarda:
`library_max`, el máximo de similitud contra la biblioteca de espectros, con umbral 0,90 en
`APRIOR_PROTECT_LIB` y en `cell_12`. Si `library_max` es bajo, la molécula no se parece a
nada de la biblioteca, es más probable que sea clase 3, y la popularidad merece menos
confianza.

```
POOLPOP_MU_efectivo = POOLPOP_MU * f(library_max)
```

con `f` monótona creciente y un solo parámetro (por ejemplo `f = 1` por encima de un umbral
y un factor reducido por debajo, con el umbral elegido en una mitad y leído en la otra).

Propiedades: un solo parámetro, ningún modelo nuevo, compatible con las guardas existentes,
y **sólo reordena**, así que no puede perder cobertura. Criterio de éxito: ΔMRR en el panel
limpio con IC95 que no cruce el cero, desglosado por `library_max` alto y bajo, y reportando
Myco aparte. Si el efecto vive sólo en las listas de `library_max` alto, la hipótesis es
falsa y se cierra.

## Lo que esta ronda no afirma

No afirma que ampliar la lista corta gane nada: la aritmética dice que rescatar las 21 hasta
la cola vale +0,0024, ruido. No afirma que el stack tenga un defecto de popularidad: lo
revisé y no lo tiene. No afirma que el 49,98 % de PubChem se transfiera a CASMI26, que tiene
otro pool y otra distribución de novedad. Y no afirma que P53 funcione: es una hipótesis con
un indicador que ya existe y un criterio que la puede matar en una tarde de CPU.
