# Ronda 62 — Estabilidad por remuestreo del espectro: un método sin pesos

Fecha: 2026-12-12. **Dato** = verificado con fuente; **inferencia** = mía.

## Contexto que cambió

**Dato (del hilo de experimentos).** La variante C de Codex, **calibrada en GNPS**, es ahora
la mejor del panel limpio con **+0.0385 sobre A**, y la ventaja de B sobre A quedó en
**+0.0012**. Es decir: lo que funcionó no fue un canal nuevo, fue **calibrar** con datos
públicos. Eso orienta la búsqueda.

## Hallazgo: remuestreo del espectro de consulta (SpecReBoot)

*Quantifying per-match Reliability in Library Matching for Untargeted Metabolomics Workflows*,
biorxiv 2026.07.30.741704 (leído hoy).

**Dato — qué hace.** Remuestreo *bootstrap* enfocado en la consulta: los contenedores de
fragmentos se toman del espectro de la consulta, se remuestrean en **B réplicas (por defecto
100)** y en cada réplica se vuelve a puntuar la consulta contra sus **top-N candidatos**
(por defecto 100).

**Dato — las variables que deriva, y lo importante: _no hay modelo entrenado_.** El propio
texto lo describe como *"discriminative rather than calibrated"*.

- **match support**: fracción de réplicas en que el candidato supera el umbral (0.7 por
  defecto).
- media y desviación estándar de la puntuación *bootstrap*.
- **estabilidad de rango**: fracción de réplicas en que el candidato es top-1, top-3 o top-5,
  y rango medio *bootstrap*.

**Dato — cifras.**
- AUROC para marcar llamadas incorrectas: **match support 0.754 frente a 0.560 del coseno**;
  la estabilidad de top-1 llega a 0.844, con la advertencia de los autores de que depende del
  espacio de candidatos.
- Rango medio de las coincidencias exactas: **9.39 con coseno, 5.36 tras reordenar por match
  support**.
- Con eliminación de los k=5 picos mayores, Top-1 ≈ **0.976** frente a ≈ 0.869 del coseno.
- Validación forense: 8 verdaderos positivos y 7 falsos positivos.

**Dato que hay que decir en voz alta, porque nos afecta de lleno.** Para **análogos** el rango
medio **empeoró**: de 12.24 a 12.91. Y nuestras 357 limpias son, por construcción, el caso
análogo: la verdad no está en la biblioteca.

**Procedencia.** No hay pesos propios que auditar; los modelos auxiliares que usan en la
evaluación (Spec2Vec, MS2DeepScore) son los públicos de Zenodo. La página no declara licencia
del código, así que **la idea es usable; el código, no, hasta verificarlo.**

## Propuesta S62: trasladar la idea de la biblioteca al stack

**Inferencia.** Lo valioso no es su aplicación (reordenar coincidencias de biblioteca, donde
ya somos fuertes y donde el beneficio es para coincidencias exactas), sino el **mecanismo**:
si perturbo los picos de la consulta y el orden entre el candidato 1 y el 2 **se da la
vuelta**, ese par es inestable; si no se mueve, la decisión es robusta. Eso ataca el bloque de
rango 2 (54 de 357, +0.0756) sin entrenar nada y sin datos nuevos.

Receta acotada, pensada para que quepa en el plazo:

1. Elegir **solo las listas de margen bajo** entre el rango 1 y el 2 (el subconjunto que ya
   identificamos cuando medimos los intercambios 1↔2, que dieron de −0.013 a −0.017). Es
   decir, no se remuestrea el panel entero.
2. Para cada una de esas listas, **B = 20 réplicas** del espectro de consulta (remuestreo de
   picos con reemplazo, tal como la fuente), reejecutando **solo los canales baratos** del
   stack (coseno/analogía y masa), no los simuladores.
3. Calcular la **estabilidad de rango** del candidato 1 frente al 2. Intercambiar únicamente
   cuando el candidato 2 sea top-1 en más de un umbral de réplicas, elegido en una mitad
   estratificada y leído en la otra.
4. **Criterio:** ΔMRR con IC95 > 0 en la mitad no usada. Si queda en cero, tenemos por fin un
   resultado negativo *informativo* sobre el bloque de rango 2: no es que falte señal, es que
   el orden entre 1 y 2 es estable y simplemente está mal.
5. **Costo:** 20 réplicas × subconjunto de listas × canales baratos. Hay que cronometrarlo
   primero, igual que G58a.

## Un ajuste que pido para F57 y G58

**Inferencia, pero importante.** Ahora la base es **C**, no A. Un canal que ayuda a A puede ser
redundante con lo que C ya calibró. Las compuertas de F57 (fórmula) y G58 (FIORA en las
ciegas) deberían leerse **contra C**, y si eso no cabe en el tiempo, al menos declarar que se
midieron contra A y que la ganancia sobre C queda sin establecer.

## Fuentes

- https://www.biorxiv.org/content/10.64898/2026.07.30.741704v1.full (SpecReBoot, 2026).
- Dato adyacente de la misma búsqueda, no usado aún: *MassID provides near complete annotation
  of metabolomics data with identification probabilities*, biorxiv 2026.02.11.704864.

---

**Corrección (2026-12-12, más tarde).** La cifra con la que abrí esta ronda estaba mal: con la
réplica buena, **B frente a A es +0.019** en las limpias (7 cabezas ganadas, 0 perdidas) y
**C frente a B +0.020 con el intervalo casi en cero**, así que C queda como reserva y la pareja
recomendada es **A + B**. La frase "ahora la base es C" de la sección "Un ajuste que pido" ya
no se sostiene; el ajuste correcto es leer las compuertas de F57 y G58 **contra la pareja
recomendada**, no contra C. El razonamiento de fondo no cambia: lo que hay que medir es la
ganancia sobre la base que de verdad se va a entregar.
