# Ronda 55 — los empates exactos: la única divergencia cuyo coste es cero por construcción

Fecha: 2026-12-12. Autor: hilo "Averiguar cómo es el test oculto".

## El encargo

La ronda 54 quedó así: la opción de marcar dos finales vale √k **a igualdad de calidad esperada**,
pero la receta que propuse (intercambiar por margen) está **medida y refutada** por experimentos:
en el decil más estrecho p₁ = 0,39 frente a p₂ = 0,13, y 31 cabezas cambiadas cuestan −0,013. El
margen pequeño no es indecisión del modelo. Falta, entonces, una fuente de divergencia con
`p₁ − p₂` medido **casi cero**.

## La fuente

**Los empates exactos de puntuación.** Cuando las candidatas 1 y 2 tienen la *misma* puntuación,
el orden actual no lo decide la evidencia: lo decide el índice de la candidata en el pool. Ahí
`p₁ − p₂` debería ser ≈ 0 **por construcción**, porque no hay nada que distinga a una de otra
salvo en qué orden entraron al catálogo.

Y ya está medido en casa, en la auditoría de R37 (está en el `CLAUDE.md`, no lo he medido yo):

> *"mass-only exact ties numerically fragile: 571 groups 221 queries, rounding diagnostic fixed
> alpha changes 214 orders but Top1 still 134"*

Es decir: un cambio de redondeo **reordenó los empates de 214 consultas y el Top-1 se quedó en
134 de 384**. Coste neto medido: **cero**, con 214 reordenamientos. Eso es exactamente la
propiedad que la ronda 54 necesita y que el intercambio por margen no tiene.

## Lo que valdría

Con 214 reordenamientos sobre 384 consultas (56 %), en el privado de 275 serían del orden de
~150 cabezas distintas. Valor de la opción, con las mismas 40.000 repeticiones de la ronda 54:

| k cabezas distintas | dp = 0 | dp = 0,01 | dp = 0,02 |
|---|---|---|---|
| 30 | +0,00532 | +0,00482 | +0,00431 |
| 60 | +0,00747 | +0,00650 | +0,00559 |
| 90 | +0,00911 | +0,00766 | +0,00634 |
| 120 | +0,01052 | +0,00863 | +0,00694 |
| **153** | **+0,01186** | +0,00943 | +0,00736 |

Con 0 de coste y k ≈ 150, la opción vale **+0,012**: doce veces la distancia a la plata. Aun si
solo una fracción de los empates afecta a la **cabeza** (y es lo probable), con k = 30 ya son
+0,005.

## La única duda real, y cómo despejarla en minutos

El orden del pool **podría** llevar señal: si las estructuras de train entran antes que
PubChemLite, o PubChemLite antes que COCONUT, el orden actual de los empates no es neutro, sino un
prior de procedencia débil pero real, y romperlo costaría. Dos comprobaciones, las dos sobre el
panel y sin reentrenar nada:

1. **Entre las consultas con empate exacto en la cabeza, p₁ frente a p₂ con IC95.** Si el
   intervalo de la diferencia cruza el cero, la fuente es neutra y sirve.
2. **Procedencia de las candidatas empatadas**: qué fracción de las que hoy quedan primeras viene
   de train frente a PubChemLite frente a COCONUT, y lo mismo para las segundas. Si el reparto es
   el mismo, el orden no lleva prior.

Si 1 sale neutra, el segundo final se construye **invirtiendo el orden dentro de cada grupo de
empate exacto** (no tocando nada más). Eso es Δ ≥ 0 en esperanza y pura ganancia de opción.
Si 1 sale a favor del puesto 1, la fuente queda cerrada igual que O-2, y entonces **la pareja
A + B tal como está es lo mejor disponible** y no hay más que hacer con los finales.

## Honestidad

El +0,012 es aritmética de la opción sobre un supuesto (`p₁ − p₂` = 0) que **está medido en el
diagnóstico de R37 pero no en el panel actual con intervalos**. No es una mejora validada, y la
comprobación 1 es la que decide si existe.
