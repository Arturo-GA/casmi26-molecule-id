# Ronda 68 — Cuánto puede decidir el leaderboard público (medición propia)

Fecha: 2026-12-12. Esto **no** es búsqueda externa: es una cuenta que hice yo, porque mañana
hay que elegir la pareja final y conviene saber qué puede y qué no puede resolver el puntaje
público.

## Dato de partida

**Dato (nuestro `COMPETITION.md`).** El leaderboard público usa **~33 % del test, unas 130
moléculas**; el privado, el resto.

**Dato (del hilo de experimentos).** B gana a A por **+0.019** en las 357 limpias, con **7
cabezas ganadas y 0 perdidas**. En el panel completo, **19 de 357** cabezas difieren entre A y
B (5.3 %).

## Cuenta

Reconstruí la distribución de rango recíproco por consulta a partir del mapa de techo del
replay (335 en rango 1, 69 en rango 2, 59 en 3-5, 59 en 6-25, 85 fuera) y medí su dispersión:
**desviación estándar 0.4143**. Esa dispersión es robusta: el rango recíproco es casi binario
(aciertas en el primer puesto o te vas a valores pequeños), así que la SD ronda 0.41-0.42 para
cualquier MRR realista entre 0.4 y 0.66.

Con eso:

| Cantidad | Valor |
|---|---|
| SD del rango recíproco por consulta | 0.4143 |
| Error estándar de un MRR absoluto medido en 130 moléculas | **0.0363** |
| Cabezas que se espera difieran entre A y B dentro de 130 (al 5.3 %) | **≈ 6.9** |
| Error estándar de la **diferencia emparejada**, si cada cabeza cambia 0.5 | **0.0101** → IC95 **±0.0198** |
| Ídem, si cambia 0.75 | 0.0152 → IC95 ±0.0297 |
| Ídem, si cambia 1.0 (un primer puesto entero) | 0.0202 → IC95 ±0.0397 |
| Cabezas ganadas que harían falta en 130 para ver +0.019, con d = 0.5 | **≈ 4.9** |

## Lectura

1. **El puntaje público no puede resolver la diferencia entre A y B.** La ventaja medida
   (+0.019) es del mismo orden que el intervalo de la diferencia emparejada en 130 moléculas
   (±0.02 a ±0.04). Un empate público, o incluso una inversión, es **perfectamente compatible**
   con que B sea mejor. Es la versión cuantitativa de la regla que ya tenemos escrita: *un
   puntaje público igual a dos decimales no demuestra predicciones idénticas*.
2. **Lo que sí resuelve el público** son diferencias grandes: con ~5 cabezas de ventaja ya se
   nota. Por eso tiene sentido medir en público un cambio de **cobertura** (A64, G58) y no un
   cambio de **orden entre isómeros**, que mueve pocas cabezas.
3. **Para elegir la pareja final**, el instrumento correcto es la comparación emparejada en el
   panel con su intervalo, no el público. El público sirve como control de que nada se rompió.
4. **Riesgo de sobreajuste al público.** Con 130 moléculas, elegir la final por el público es
   elegir por ~5 cabezas. El privado son ~270 moléculas distintas.

## Límite de esta cuenta

La SD la calculé sobre una reconstrucción de la distribución de rangos del replay, no sobre los
rangos reales por consulta de A y B. El número exacto cambia un poco; la conclusión (±0.02 a
±0.04 en 130 moléculas) no, porque depende de cuántas cabezas difieren y de cuánto cambia cada
una, no del MRR medio. Si el hilo de experimentos tiene los rangos por consulta de A y B,
puede hacer la misma cuenta exacta en un minuto: `SE = sqrt(suma de d_i^2) / n`.
