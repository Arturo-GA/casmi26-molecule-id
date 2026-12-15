# Ronda 70 — Calibrar cada canal antes de fusionar (lo único que hoy sabemos que funcionó)

Fecha: 2026-12-12. **Dato** = verificado con fuente; **inferencia** = mía.

## El hilo conductor del día

**Dato (del hilo de experimentos).** Lo único que hoy dio una ganancia clara en el panel no fue
un canal nuevo: fue **calibrar** (la variante C de Codex, calibrada en GNPS). Y la restricción
operativa es que solo se puede medir lo que se calcula **sobre los puntajes guardados** de las
607 listas, porque reproducir el pipeline con listas nuevas es caro.

**Inferencia.** Entonces la familia de ideas con mejor relación valor/costo que queda es
**recombinar lo que ya está guardado**, no añadir una señal más.

## Dato externo: cuánto vale fusionar bien

De **MS-AGG** (arXiv 2611.40614, MIT, `HassounLab/MS-AGG`), que ya está en el encargo de fusión
aprendida para Codex:

- **ICEBERG solo: 35.94 % Hit@1.**
- **Logística puntual (pointwise) sobre los mismos puntajes: 40.38 %.**
- **LambdaMART: 46.98 ± 0.21 %.**
- Variables derivadas **solas**, sin ningún simulador: **24.05 %**; sumando ICEBERG 44.60 %;
  sumando FLARE 47.03 %.
- Y la convención de valores ausentes que ya adoptamos: *"RRF and Borda rank only the finite
  entries… assign no contribution to missing entries"*.

**Lectura.** Hay dos saltos distintos y conviene no confundirlos. El salto grande (35.94 →
46.98) es de un **ranker aprendido**. Pero ya el salto pequeño (35.94 → 40.38, **+4.4 puntos**)
lo da una **logística puntual**, que es un modelo de dos parámetros por canal. Eso último es
barato, se entrena sobre puntajes guardados y no necesita LambdaMART ni librerías nuevas.

Refuerzos de la misma idea en otras fuentes de hoy: **COSMIC** usa **escalado de Platt** para
convertir su puntaje en probabilidad; **MassID/DecoID2** convierte a posteriores que **suman 1
por consulta** incluyendo un comodín de "desconocido"; **msbuddy** calibra sus posteriores por
fórmula. Es el mismo patrón en cuatro trabajos independientes.

## Propuesta M70 (post-hoc puro, sobre los puntajes ya guardados)

Hoy fusionamos con **z dentro de la lista** (media de columna al ausente) y un λ por canal. Un
z no es una probabilidad: trata igual una separación de 1 σ en un canal bien resuelto y en uno
ruidoso.

1. Para cada canal con puntaje guardado, ajustar en **una mitad estratificada** una aplicación
   de **puntaje → P(ser la verdad)**: logística de dos parámetros sobre el z dentro de la lista
   (y, como variante, isotónica, que no supone forma).
2. Fusionar sumando **log-odds calibrados** en vez de z con λ. Esto quita los λ a mano: el peso
   de cada canal queda implícito en la pendiente que le ajustó su propia mitad.
3. Leer **una sola vez** en la otra mitad. Reportar también Top-1, porque un cambio de
   calibración puede mover MRR sin mover Top-1.
4. **Controles obligatorios**, los tres baratos:
   - (a) control actual (z + λ) en la misma mitad;
   - (b) **etiquetas permutadas** al ajustar la calibración: si la ganancia sobrevive, es
     sobreajuste, no calibración;
   - (c) número de parámetros ajustados frente a número de listas: con 357 listas limpias y dos
     parámetros por canal, hay que declarar cuántos canales entran. **Si son muchos, entran solo
     los que ya tienen λ distinto de cero.**
5. **Criterio:** ΔMRR con IC95 > 0 en la mitad no usada, contra la pareja que se entrega, y sin
   empeorar las 74 listas timsTOF, que son el dominio del test.

**Relación con el encargo de Codex.** Si la fusión aprendida tipo LambdaMART ya está corriendo,
**M70 no la reemplaza: es su control barato**. Conviene reportar los dos juntos, porque si la
logística puntual captura casi toda la ganancia, el ranker aprendido añade riesgo de
sobreajuste sin añadir puntos. Y si el ranker gana mucho más, eso también se sabe mirando el
mismo panel.

**Límites, dichos antes.** Las cifras de MS-AGG son sobre **pools por fórmula de MassSpecGym**
con la verdad presente; nuestras listas son por masa y con la verdad a menudo ausente. No
espero sus puntos; espero el **mecanismo**. Y a dos días del cierre, cualquier cosa que ajuste
parámetros sobre 357 listas tiene que pasar el control de etiquetas permutadas antes de que
alguien la ponga en un envío.

## Fuentes

- MS-AGG, arXiv 2611.40614 (cifras de Hit@1 y convención de ausentes).
- COSMIC, *Nature Biotechnology* 2022, doi 10.1038/s41587-021-01045-9 (Platt).
- MassID/DecoID2, biorxiv 2026.02.11.704864 (posteriores que suman 1).
- msbuddy 2.1 (posteriores calibrados por fórmula), ronda 57.
