# 08 · Validación: cómo medir sin engañarse

El LB público son ~130 moléculas y cinco envíos al día. Todo lo que se decide se
decide en validación local, y casi todos los equipos que escribieron en el foro
perdieron envíos por una validación que medía otra cosa. Esta página junta esas
trampas con lo que la literatura ya había advertido.

Etiquetas: **[paper]**, **[LB]**, **[foro]**, **[lectura]** (inferencia nuestra).

## 1. Tres preguntas, en este orden

1. **Cobertura**: ¿la conectividad correcta (con la clave del scorer) está entre los
   candidatos de la ventana de masa o entre los generados?
2. **Orden**: cuando está, ¿en qué puesto queda?
3. **Lista completa**: MRR@25, top-1 y top-25 sobre *todas* las moléculas retenidas,
   incluidas las que no tienen candidato correcto.

Mirar 1 y 2 por separado dice si hay que trabajar en candidatos o en ranking. Un
fallo de cobertura vale cero por bueno que sea el ranker.

## 2. Fugas, de la más burda a la más sutil

Medido sobre train reteniendo ~1/5 de los espectros (notebook de Dmitrii Gluzdov)
**[foro]**:

| Cómo se parte | Identidades retenidas que también están en train |
|---|---|
| al azar por espectro | 97.7 % |
| por `inchikey14` almacenado | 0.9 % (alias de tautómeros) |
| por identidad del scorer | 0 % |
| por identidad, pero comparten esqueleto Bemis–Murcko con train | 58.2 % |
| por esqueleto | 0 % |

Otras fugas documentadas:

- **Retener por `ingest_lib`**. Las 250 estructuras de `enveda-np-examples` tienen
  55 599 espectros en otras ocho librerías. Si solo se quitan sus filas de np-examples,
  una búsqueda de librería las encuentra y la validación da 0.33–0.37 cuando el LB da
  0.15 **[foro]** (hilo [741597](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/741597)).
- **Pesos preentrenados sin partición documentada**. Los modelos públicos de huellas y
  los rankers vienen sin lista de moléculas de entrenamiento. Cualquier panel
  evaluado con ellos es optimista **[foro]**.
- **Estructuras casi idénticas en lados distintos**. Las librerías contienen series de
  análogos (química combinatoria); para predecir huellas, un átomo de diferencia no
  cambia nada y la partición por identidad no lo evita (Bushuiev et al., DreaMS)
  **[paper]**. Un split aleatorio del 2 % de estructuras dio top-1 de 0.694 offline a
  un modelo de huellas que luego bajó el LB **[foro]** (hilo [742055](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/742055)).
- **Duplicados**. 77 774 espectros de MassSpecGym son casi-duplicados (coseno > 0.99)
  de otro del mismo compuesto (Spectraverse) **[paper]**.
- **Memorización que parece acierto**. En CASMI 2016, el equipo de CSI:FingerID vio
  que su mejor candidato coincidía con un compuesto de su entrenamiento en 67 retos y
  envió una segunda entrada reentrenada sin ellos para medir la generalización
  (Schymanski et al. 2017) **[paper]**.

Comprobación obligatoria **[foro]**: correr la búsqueda de librería sobre el conjunto
retenido y exigir **cero** auto-coincidencias por InChIKey14 (mejor coseno 0.000). Si
devuelve alguna, todo lo que se mida después está inflado.

Particiones más estrictas en la literatura **[paper]**:

- MassSpecGym: ninguna molécula de test a distancia de edición MCES < 10 de una de
  entrenamiento.
- DreaMS: histogramas de Murcko (cuentan anillos y conectores del esqueleto), con una
  relación de "subhistograma" relajada para moléculas de 4 anillos o más.

## 3. Que el conjunto retenido se parezca al test

- **Espectros por molécula**. El test público promedia 3.03 espectros por molécula;
  los holdouts de un equipo, 4.34 y 4.99. Una feature de agregación midió +0.019 con
  sus conteos y **+0.0065 ± 0.0033** al remuestrear a los conteos del test **[foro]**
  (hilo [742055](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/742055)). Un solo remuestreo vale ±0.011: promediar cinco o más. Y no mezclar
  escalas: aplicar a un número "con conteos igualados" una conversión CV→LB ajustada
  con conteos completos subestimó un envío 4×.
- **Instrumento frente a química**. Solo 1 184 filas timsTOF de train no son de
  `enveda-180`, y pertenecen a las 250 estructuras de np-examples. "Validar en
  timsTOF" es, en la práctica, validar en química tipo fármaco **[foro]**.
- **`enveda-np-examples` no ordena configuraciones como el LB** **[LB]**. Son
  moléculas conocidas con muchos espectros públicos: mucho más fáciles que el test.
  249 de las 250 están en COCONUT.
- **Dos proxies pueden discrepar** **[foro]** (hilo [743254](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/743254)): un holdout de librerías
  públicas tipo clase 2 y un panel pequeño de productos naturales en timsTOF. Para un
  cambio, uno predijo la ganancia del LB y el otro quedó plano; para otro, al revés.
  Cuando el cambio apunta a química de productos naturales, el panel timsTOF predijo
  mejor. Mirar los dos.
- **Composición**: positivo/negativo ~80/20 y `[M+H]+` / `[M-H]-` dominantes (según
  el test visible, que es solo un marcador de formato), con masas hasta 1 159 Da y no
  las 246–439 del visible.

## 4. El panel de isómeros

La métrica de desarrollo más sensible que encontró el foro (hilo [743254](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/743254)):

- por molécula: la respuesta más sus mejores rivales **de la misma fórmula**, unas
  decenas como tope, ordenados por el ranking de primera etapa;
- es más sensible que el MRR global porque quita los señuelos fáciles que diluyen las
  diferencias entre scorers;
- riesgo: el canal que elige los rivales sesga el panel hacia sus propios puntos
  ciegos. Remedio: construir paneles desde varios datasets y exigir que el cambio se
  sostenga en todos y en las listas completas.

Conversión a escala de LB (mismo hilo): la ganancia de panel se encoge dos veces.

1. **Dilución**: solo se mueven las moléculas cuyo resultado se decide entre isómeros,
   más o menos un tercio. Un +0.03 de panel es ~+0.01 global.
2. **Solapamiento**: parte de la señal ya la llevaba el resto del pipeline.

## 5. Cuánto ruido hay

| Fuente | Tamaño |
|---|---|
| semilla del ranker GBDT | ±0.006–0.007 de MRR |
| una molécula del test completo | 0.0025 |
| una molécula del LB público (~130) | ~0.008 |
| error estándar de la diferencia entre dos envíos en el LB público | ~0.016 |
| umbral práctico de "se ve en el LB" | ~0.03 |
| un remuestreo de espectros por molécula | ±0.011 |

Con esos números, el LB no sirve para elegir entre variantes: sirve para confirmar
saltos grandes. Dmitrii Gluzdov envió cinco variantes de una perilla cada una y todas
cayeron a una molécula o molécula y media de la versión base.

## 6. Trampas de método que costaron envíos a otros

- **Ajustar y medir en el mismo panel**: +0.065 medido, +0.023 real (2.8×). Congelar
  la configuración y medir en paneles que no se usaron para ajustar.
- **Simular clase 3 borrando la respuesta del pool**: sobreestima ~3×. Un producto
  natural bien documentado que falte del pool es una situación que casi no ocurre.
  Una regla de promoción ajustada así subió el replay de 0.519 a 0.718 y bajó el LB de
  0.386 a 0.374 **[LB]**.
- **AUC sobre una cohorte seleccionada**: una feature con 80.3 % de "verdad por encima
  del isómero" movió 4 moléculas de 249.
- **Controles que no pueden fallar**: señal isotópica de cloro con separación de 100×
  frente al control y 8.5 % de precisión real.
- **Artefactos indexados por el test visible**: quedan vacíos en el re-run y el
  pipeline devuelve su baseline sin avisar. Todo lo que dependa de las masas del test
  se calcula dentro de la corrida.
- **Feature marginal frente a feature aislada**: medir siempre el efecto de añadirla
  al ranker completo, con un control fuera de fold que debe dar exactamente +0.0000.

## Reglas

- **V1.** Partir por la clave del scorer recalculada; añadir una variante por
  esqueleto.
- **V2.** Comprobar cero auto-coincidencias de librería en el conjunto retenido.
- **V3.** Reentrenar o auditar todo componente aprendido sin las identidades
  retenidas; no fiarse de paneles evaluados con pesos públicos.
- **V4.** Igualar espectros por molécula, polaridad y aductos al test; promediar
  varios remuestreos.
- **V5.** Reportar cobertura, orden y MRR por separado, y por instrumento, aducto y
  polaridad.
- **V6.** Mantener un panel de isómeros de la misma fórmula, construido desde más de
  un dataset.
- **V7.** No ajustar en el panel donde se mide.
- **V8.** No creer diferencias de LB menores de ~0.03 ni de validación menores que el
  ruido de semilla; promediar semillas.
- **V9.** Un envío por cambio grande, nunca por perilla.
