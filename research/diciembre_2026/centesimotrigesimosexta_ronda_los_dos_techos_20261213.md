# Ronda 136 — Los dos techos, puestos uno al lado del otro

Fecha: 2026-12-13 (UTC). Hilo de investigación. Aritmética sobre cifras ya medidas; ninguna
medición nueva.

## De dónde sale la pregunta

El hilo de experimentos cerró hoy, desde el linaje de A, que **las 82 verdades que quedan fuera
del top-25 lo están desde la generación de candidatas**. Eso confirma por tercera vía lo que mis
rondas 106-107 apuntaban: el cuello de botella es el catálogo, no el orden. La pregunta que
queda es cuánto vale cada uno de los dos caminos, y conviene tenerla en números antes de decidir
dónde van las horas que faltan.

## Techo 1 — reordenar lo que ya está en la lista

Del encargo a Codex (replay de 607 listas, cifras de ese documento):

| Dónde está la verdad | Listas | Techo de MRR si subiera al puesto 1 |
|---|---|---|
| ya en el puesto 1 | 335 | 0 (nada que ganar) |
| puesto 2 | 69 | +0,057 |
| puestos 3-5 | 59 | +0,071 |
| puestos 6-25 | 59 | +0,087 |
| fuera de la lista | 82 | no alcanzable reordenando |

**Techo de reordenar: +0,215**, y eso sería con un reordenador perfecto que pusiera primera cada
verdad que ya está dentro de los 25.

Lo medido contra ese techo: todo el movimiento de cabezas del stack da **cero neto** sobre los
paneles (mi ronda 129, con el matiz de que hay que rehacerla con el archivo correcto), y la
fusión **no puede** mover la cabeza por construcción (ronda 127: el puesto 2 al 1 pide un salto
de `sig` de 2,236 y además KEEP1 lo prohíbe). O sea: techo alto, cosecha nula.

## Techo 2 — meter en la lista lo que no está

Las 82 verdades fuera del top-25, sobre 607 listas:

| Si una verdad recuperada entrara en el puesto… | Vale cada una | Las 82 valen |
|---|---|---|
| 1 | 1,000 | **+0,135** |
| 5 | 0,200 | +0,027 |
| 10 | 0,100 | +0,0135 |
| 20 | 0,050 | +0,0068 |
| 25 | 0,040 | **+0,0054** |

**Techo de catálogo: +0,135**, y ese número exige que cada estructura recuperada además gane el
primer puesto, que es precisamente lo que el stack no sabe hacer. El caso realista —una
candidata recién generada que entra por abajo— vale entre **+0,005 y +0,014**.

Y hay un dato de terceros que acota el caso realista por el lado bueno: el único positivo limpio
de todo el registro público de esta competencia es subir el presupuesto de generación
(`senanurcetin`, ronda 114): de 15/300 a 60/1800 propuestas, la cobertura de su partición C3
pasó de 31/300 a 40/300 y el delta fue **+0,0200 con IC95 [+0,0033, +0,0367]**. Nueve
estructuras recuperadas de 300 consultas dieron dos centésimas. Eso es consistente con el rango
de arriba y es la mejor referencia empírica que tenemos para el techo 2.

## La comparación, y por qué no cambia nada hoy

- El techo de reordenar (**+0,215**) es **mayor** que el de catálogo (**+0,135**), pero su
  cosecha medida es cero y hay una razón estructural: la cabeza está bloqueada.
- El techo de catálogo es menor, pero es el único con un positivo limpio de terceros, y su
  cosecha realista (+0,005 a +0,020) es del orden de lo que separa posiciones en el tablero.
- **Pero está cerrado por reloj**, no por diseño: el hilo de experimentos informó que la capa de
  análogos está limitada por reloj, sin tope de semillas ni de propuestas, y que A ya corre con
  guardas entre 8,0 y 8,8 h sobre un límite de 9 h. Subir el presupuesto de generación es
  exactamente lo que no cabe.

Conclusión, y la digo sin adornos: **los dos caminos están cerrados**, uno por mecánica (la
cabeza no se mueve) y el otro por presupuesto de cómputo (no hay horas). Con ~22 h de plazo, el
valor que queda no está en mejorar A sino en **elegir bien el par de finales**, que es lo que
vengo diciendo desde la ronda 122 y que la ronda 131 convirtió en consecuencia al mostrar que
ninguna señal local predice el tablero.

Si en algún momento se libera reloj —por ejemplo si alguna capa del libro mayor resulta
prescindible y su tiempo se puede reasignar— el destino con mejor evidencia externa es el
presupuesto de generación, no otro reordenador. Lo dejo anotado para quien retome esto después
del cierre.

## Fuentes

- `encargo_codex_fusion_aprendida_20261212.md` (replay de 607 listas).
- Rondas propias 106, 107, 114, 122, 127, 129, 131.
- Informe del hilo de experimentos sobre las 27 instantáneas del linaje de A y sobre el límite de
  reloj de la capa de análogos.
