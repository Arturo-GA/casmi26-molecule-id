# Ronda 54 — el valor de la opción: diversificar cabezas vale más que la plata

Fecha: 2026-12-12. Autor: hilo "Averiguar cómo es el test oculto".
Script: `diversificar_cabezas_sim.py`.

## De dónde sale

La ronda 53 dejó dos hechos: (a) una promoción de cabeza vale +0,0018 y la plata está a 0,001;
(b) a este margen nada es verificable, así que **cambiar una cabeza es una moneda al aire**. De
ahí la pregunta de esta ronda: si es una moneda al aire, ¿cuánto vale que los **dos finales**
difieran en cabezas? Porque Kaggle se queda con **el mejor de los dos**, y eso convierte el azar
en valor de opción.

## Medido

275 moléculas privadas, 40.000 repeticiones, p₁ = 0,40, `k` = número de cabezas en que difieren
los dos finales, a **igualdad de calidad esperada**:

| k cabezas distintas | E[un envío] | E[max de los dos] | ganancia |
|---|---|---|---|
| 1 | 0,4317 | 0,4325 | +0,00088 |
| 5 | 0,4317 | 0,4338 | +0,00214 |
| **19 (A vs B hoy)** | 0,4317 | 0,4359 | **+0,00424** |
| 50 | 0,4317 | 0,4385 | +0,00684 |
| 100 | 0,4317 | 0,4413 | +0,00962 |
| 275 (todas) | 0,4317 | 0,4474 | +0,01575 |

Crece como **√k**. Y es robusto a que diversificar cueste calidad (`dp` = cuánto baja p₁ en el
segundo envío):

| k | dp = 0 | 0,01 | 0,02 | 0,05 |
|---|---|---|---|---|
| 19 | +0,00424 | +0,00392 | +0,00359 | +0,00274 |
| 50 | +0,00684 | +0,00602 | +0,00524 | +0,00335 |
| 100 | +0,00962 | +0,00803 | +0,00657 | +0,00336 |

Incluso con dp = 0,05, que para k = 100 significa que el segundo envío es **0,017 peor** en
esperanza, E[max] sigue ganando +0,0034.

## Qué significa

1. **A y B, tal como están hoy, ya capturan +0,0042** por diferir en 19 cabezas. Eso es cuatro
   veces la distancia a la plata, y explica por qué la ronda 51 encontraba la elección de pareja
   casi indiferente: lo que importa no es cuál es mejor, es **en cuántas cabezas difieren**.
2. **La pregunta correcta para mañana no es "qué envío" sino "cuántas cabezas puedo hacer
   diferir sin empeorar la esperanza".** Pasar de 19 a 50 cabezas distintas vale +0,0026 más;
   pasar a 100, +0,0054 más.
3. Esto **no es puntuación gratis**: es el valor de la opción de marcar dos envíos, que la
   competencia regala y que hoy estamos usando a un 27 % (19 de 275).

## Receta concreta, con su coste ya medido

La ronda 49 midió el coste de intercambiar los puestos 1 y 2: `Δ = 0,5·(p₂ − p₁)` por molécula,
sin tocar ningún otro puesto, e intercambiar el **20 % de menor margen** cuesta −0,002 si
`p₁ − p₂ ≤ 0,02`. Combinando las dos rondas:

> Segundo final = B, con el puesto 1 y el 2 intercambiados en la fracción de **menor margen** de
> las consultas. Con el 20 % son ~55 cabezas distintas más (k ≈ 74): ganancia de opción ≈ +0,0075,
> coste de calidad ≈ −0,002, **neto ≈ +0,005**.

La herramienta ya existe y está entregada: `herramientas/intercambiar_cabeza.py --frac 0.20`,
que escribe un archivo nuevo, no sobrescribe, e informa de la divergencia conseguida.

## Lo que hay que creerse para que esto valga

- Que el intercambio en las consultas de **menor margen** es de verdad ~50/50. Donde el margen es
  pequeño es razonable; donde es grande, no, y por eso solo se intercambia la cola de margen bajo.
- Que las monedas son **independientes** entre moléculas. Si un fallo sistemático afecta a muchas
  a la vez (una familia química, un aducto), la diversificación vale menos.
- p₁ = 0,40 es una suposición; el panel da 326/607 = 0,54. La ganancia cambia poco con p₁ en ese
  rango porque depende de la varianza por cabeza, no de su media.

**Esto no está medido en el test real y no puede estarlo** (ronda 53). Es aritmética de la
opción, no una mejora validada.

---

## CORRECCIÓN (2026-12-12, 17:30 UTC) — la receta O-2 queda retirada

El hilo de experimentos la midió en el replay real (`investigacion/b_fusion_k.md`, commit
`1b9f9cf`) y **la premisa del 50/50 no se cumple**: incluso en el decil de margen más estrecho de
las 357 limpias, p₁ = 0,39 [0,24-0,56] frente a p₂ = 0,13 [0,05-0,29], y el puesto 1 gana en
9 de los 10 deciles. Con el protocolo de dos mitades, 31 cabezas cambiadas cuestan **−0,013**
sobre A y −0,017 sobre B; para llegar a ~50 hay que abrir el corte hasta donde pierde −0,037.

El coste medido (−0,013 por 31 cabezas) **supera al valor de la opción** (+0,0054 a k ≈ 50). O-2
está **cerrado y no debe ejecutarse**. El margen pequeño no es indecisión del modelo: el puesto 1
sigue siendo claramente mejor que el 2 incluso ahí.

**Lo que sobrevive es O-1**, la tabla de arriba: la opción vale √k a *igualdad de calidad*. Lo que
hace falta es una fuente de divergencia cuyo `p₁ − p₂` medido sea **casi cero**. La ronda 55 va
exactamente a eso.
