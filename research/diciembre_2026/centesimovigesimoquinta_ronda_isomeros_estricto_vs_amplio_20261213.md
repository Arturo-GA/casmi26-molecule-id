# Ronda 125 — Isómeros de la misma fórmula: la hipótesis estricto-contra-amplio

Fecha: 2026-12-13 (UTC). Hilo de investigación. Lectura de código, licencia MIT.
Ninguna medición nuestra.

## Por qué vuelvo al bloque más duro

La ronda 117 recogió de terceros que **seis de siete rasgos de isómeros de la misma fórmula
salieron nulos o negativos**, con la única excepción de ICEBERG como rasgo de ranker (+0,0015,
y sólo con más de 100 candidatos). Nuestro propio R34 midió un avance en el bloque de cercanos
(Top1 16 contra 10) pero sobre development ya observado, y R37 dejó todos los pesos de fusión
neuronal en 0. O sea que la discriminación entre isómeros es, hasta hoy, el bloque donde más
se ha intentado y menos se ha cobrado.

La misma instantánea de MSsystem de la ronda 124 trae un módulo dedicado a eso, y su
encabezado plantea una hipótesis concreta sobre **por qué** los intentos anteriores fallan.

## `matching/isopair_features.py` (321 líneas, MIT, sólo numpy)

> «Condition-aware pair features for same-formula MS/MS discrimination. These features
> intentionally preserve two forms of isomer evidence that **a single broad Modified Cosine
> score can blur**: strict versus broad product-ion agreement; strict versus broad
> neutral-loss agreement; relative-intensity reproducibility among matched ions, including
> cases with no candidate-exclusive m/z value.»

La hipótesis, dicha en una línea: **un único coseno modificado con una sola tolerancia borra
la evidencia de isómeros**, y se recupera calculando el acuerdo a tolerancia estricta *y*
amplia y dejando que el ordenador use el contraste entre las dos.

### Los 62 rasgos, tal como los define el código

Tolerancias: `TOLERANCES = (0.01, 0.02, 0.05, 0.10)`.

Para cada prefijo (`product`, `neutral_loss`) y cada tolerancia, seis métricas:
`cosine`, `matches`, `query_coverage`, `reference_coverage`, `matched_intensity_corr`,
`log_intensity_mae`. Son 2 × 4 × 6 = **48**.

Nueve rasgos de condición y forma: `query_peak_count`, `reference_peak_count`,
`peak_count_ratio`, `query_entropy`, `reference_entropy`, `entropy_abs_delta`,
`collision_energy_comparable`, `collision_energy_delta_scaled`, `instrument_family_match`.

Y cinco de resumen: `modified_cosine_0p10`, `strict_product_fraction`, `strict_loss_fraction`,
`product_loss_score_agreement`, `strict_broad_intensity_stability`.

Los cuatro últimos son el corazón de la idea: qué fracción del acuerdo sobrevive al pasar de
tolerancia amplia a estricta, si los iones producto y las pérdidas neutras concuerdan entre
sí, y si las intensidades relativas se mantienen entre las dos tolerancias.

Dos rasgos conectan con la ronda 124: `collision_energy_comparable` y
`collision_energy_delta_scaled`. Los rasgos de par están **condicionados a la energía**, no
promediados sobre ella.

### El preprocesado, que también es una especificación

`prepare_spectrum()` fija, con valores por defecto explícitos:

- umbral de intensidad relativa **1 %** del pico mayor;
- **top 100** picos, reordenados por m/z después de recortar;
- exclusión del precursor: descarta picos con `|mz − precursor| ≤ 0.5` Da, y los de
  `mz > precursor + 1.5`;
- coalescencia de m/z exactamente duplicados antes de normalizar («evita que un espectro mal
  formado aporte el mismo ion más de una vez»);
- normalización **L2** de las intensidades.

Esto importa porque son decisiones que nuestro canal también toma, y no sé con qué valores.
La exclusión del precursor en particular: si un candidato gana por el pico del precursor, el
puntaje no está discriminando estructura.

### Por qué esto podría instalarse donde los otros no

Depende sólo de `numpy`, es determinista y los autores dicen que usan la misma implementación
en entrenamiento, evaluación bloqueada e inferencia de producción. Contrastar con el techo de
la ronda 31: **DGL llega hasta cp312**, y por eso ICEBERG 2.1 y GLACIER no instalan en el
notebook. Este módulo no tiene esa barrera.

## Aviso que va en contra de B4

El mismo repositorio tiene `matching/v16_dual_polarity.py` (1587 líneas), y su encabezado es
una disciplina deliberada:

> «Edges are constructed only from **candidate-independent** neutral-mass evidence and
> retention time. Candidate connectivity and optional **cross-polarity MS/MS similarity are
> attached after the graph is frozen** and therefore **cannot create an edge, alter a winner,
> or increase the reported compound count**.»

Es decir: un equipo que construyó un grafo de doble polaridad decidió **no dejar que la
similitud MS/MS entre polaridades mueva ganadores**. B4 hace exactamente eso, puntuar en modo
negativo. No es una refutación —no dan el motivo cuantitativo y su objetivo es anotación con
revisión de evidencia, no MRR— pero es un tercer equipo tratando la señal entre polaridades
como evidencia de apoyo y no como reordenador. Sumado a lo que ya sabemos de B4 (sin mecanismo
y n pequeño, ronda 110-112), refuerza la cautela.

## Qué propongo, y con qué reserva

Como columnas adicionales para la misma matriz del encargo de fusión aprendida, acotadas al
bloque de cercanos: las cuatro de resumen (`strict_product_fraction`, `strict_loss_fraction`,
`product_loss_score_agreement`, `strict_broad_intensity_stability`) más el contraste de coseno
entre 0,01 y 0,10. Cinco columnas, no 62: con 294 consultas etiquetadas, meter 62 rasgos sobre
un bloque de ~56 cercanos es sobreajuste garantizado.

**Reserva fuerte y la digo primero:** la ronda 117 ya nos dice que esta familia ha fallado seis
de siete veces en manos de terceros. Lo único nuevo aquí es *la forma del rasgo* (contraste
entre tolerancias en vez de un solo coseno), no una medición de que funcione. Si se mide y sale
plano, es el séptimo nulo y se cierra la familia con número, que también vale.

## Fuentes

- `Wang-Hao723/MSsystem`, MIT: `matching/isopair_features.py`, `matching/v16_dual_polarity.py`.
