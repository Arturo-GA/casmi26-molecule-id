# Ronda 64 — ¿Y si parte del bloque "fuera de lista" es un aducto mal supuesto?

Fecha: 2026-12-12. **Dato** = verificado con fuente; **inferencia** = mía.

## La pregunta que no habíamos hecho

**Dato (nuestro).** El bloque más grande del mapa de techo es la verdad **fuera de la lista**:
85 de 607 listas, **+0.140**. Siempre lo tratamos como un problema de **cobertura**: la
molécula no está en el catálogo.

**Dato (nuestro, y aquí está el hueco).** Nuestra auditoría de ventana midió que **0 de 522
listas con la verdad dentro** la tienen fuera de ±10 ppm. Pero eso solo cubre las listas donde
la verdad **sí** está en el pool. Para las 85 donde **no** está, nadie comprobó si la masa
neutra de la verdad encaja con el aducto **declarado**. Si no encaja, el fallo no es de
catálogo: es de **hipótesis de aducto**, y se arregla con aritmética, no con más moléculas.

## Por qué es plausible (dato externo)

*A Perspective on Unintentional Fragments and Their Impact on the Dark Metabolome…*
(PMC12728610, ACS 2025) y el debate que recoge:

- La estimación extrema de ~**70 %** de iones atribuibles a fragmentos en fuente (ISF) viene de
  un estudio de ~931 000 estándares a 0 V de CID; los autores de la perspectiva la **discuten**
  por no generalizable.
- Las estimaciones en **extractos biológicos** son mucho menores: **2 % a 35 % de los picos
  detectados, la mayoría por debajo del 10 %**, y **menos del 11 %** contado por metabolitos.
- Por tipo de aducto, un estudio reporta **67 % de ISF en `[M+H]+` frente a menos del 1 % en
  `[M+Na]+`**.
- Las pérdidas más comunes en bibliotecas de referencia son **agua y amoniaco**, y la de agua
  la impulsan los hidroxilos.
- Caso directamente pertinente: un estudio de 2025 (Houriet *et al.*) encontró que **los ISF de
  metabolitos vegetales glicosilados se trataron como analitos independientes**, causando
  errores de anotación.

**Inferencia.** Nuestro test son productos naturales, con glicósidos y polifenoles ricos en
hidroxilos, medidos en `[M+H]+` en el **79.1 %** de los espectros visibles. Es exactamente la
combinación donde la literatura reporta más ISF. Si una fracción pequeña de las consultas es en
realidad el fragmento de una molécula más grande, su verdad está sistemáticamente **18.0106 Da
(agua), 17.0265 (amoniaco) o 162.0528 / 146.0579 / 132.0423 (hexosa, desoxihexosa, pentosa)**
por encima de la masa neutra que supusimos, y por eso nunca entró al pool.

Y hay un detalle a favor: la lista canónica de aductos de Enveda incluye `[M-H2O+H]+` y
`[M-H4O2+H]+`, es decir, el propio organizador contempla precursores con pérdida de agua.

## Propuesta A64: censo aritmético, minutos, sin datos nuevos

Sobre las listas del panel donde la verdad quedó **fuera de la lista** (85 en el replay de 607;
el subconjunto limpio es el que decide):

1. Calcular la masa neutra monoisotópica de la verdad (ya tenemos su SMILES) y la del
   precursor observado.
2. Probar, una por una, hipótesis alternativas de aducto/ISF: la verdad es más pesada en
   **18.0106** (pérdida de agua), **17.0265** (amoniaco), **36.0211** (dos aguas),
   **162.0528**, **146.0579**, **132.0423** (azúcares), y también el cruce de aductos entre
   los siete que aparecen en el test visible.
3. Contar cuántas de las 85 quedan **explicadas** por alguna hipótesis dentro de 20 ppm.
   Reportar el conteo por hipótesis y la aritmética de valor: cada rescate a rango 1 vale
   1/85 del bloque, y el bloque entero vale +0.140.
4. **Control obligatorio contra la casualidad**: repetir el mismo conteo con **desplazamientos
   falsos** de masa similar pero sin sentido químico (por ejemplo 18.5, 20.1, 150.0). Si los
   falsos explican tantos casos como los reales, el hallazgo es coincidencia de densidad del
   catálogo y la línea se cierra ahí.

**Si el censo da cero**, queda establecido que el bloque fuera de lista es cobertura pura, y eso
cierra definitivamente la discusión de aductos. **Si da más que el control**, el arreglo es
barato: generar un segundo pool a la masa neutra desplazada y fusionarlo, sin tocar el
reordenador.

**Costo:** aritmética sobre 85 listas. Minutos de CPU. No necesita descargas, ni pesos, ni
entrenamientos, ni la GPU.

## Fuentes

- *A Perspective on Unintentional Fragments and Their Impact on the Dark Metabolome,
  Untargeted Profiling, Molecular Networking, Public Data, and Repository Scale Analysis*,
  https://pmc.ncbi.nlm.nih.gov/articles/PMC12728610/ (ACS, 2025).
- Estimación discutida de ~70 %: Giera *et al.* (2024), recogida en esa perspectiva.
- Houriet *et al.* (2025), caso de ISF en metabolitos vegetales glicosilados, citado allí.
- Lista canónica de aductos de Enveda: `load.py` de Enveda-180 (leído en ronda anterior).
