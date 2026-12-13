# Negativos en los simuladores: la medición por fin puntúa, y gana

Medido el 2026-12-13. Kernel `casmi26-neg-blind-measure` **v9**, fusión en CPU con
`exp102/neg_fuse2.py` → `exp102/neg_fuse2.log`.

## Lo que costó que la medición puntuara: cuatro versiones

| versión | resultado | causa |
|---|---|---|
| v6 | 0 puntuadas | el paquete trae `rdkit-2025.3.6-cp312` y Kaggle corre Python 3.13 |
| v7 | 0 puntuadas, **sin una sola línea `[rdkit]`** | mi arreglo exigía que el nombre terminara en `.whl`, y las ruedas se guardan como `*.whl.ice`, renombradas a propósito para que el glob del notebook no las coja |
| v8 | 0 puntuadas, pero el cambio de rueda **sí ocurrió** | bajé la última (2026.09.3) y ICEBERG la rechaza él mismo: «ICEBERG needs 2025.03.x (Kekulize differs in 2026.03)» |
| **v9** | **1150 de 1150 puntuadas, `status: ok`** | pedir `rdkit==2025.3.6` para cp313, y apuntar las ruedas de GLACIER a la copia parcheada y no al montaje de solo lectura |

v9: 46 moléculas, 1150 candidatas, **todas puntuadas por ICE y por GLACIER**, 346 s, con
`COV = ('[M+H]+', '[M+Na]+', '[M-H]-', '[M+Cl]-', '[M+CHO2]-', '[M+NH4]+')`.

## Y entonces la fusión dio exactamente cero, y era un fallo mío

`neg_fuse.py` reportó **delta +0,00000** con 0 cabezas cambiadas. Antes de escribirlo como resultado
lo comprobé, y menos mal: **las claves casan al 100 %** (46 de 46 moléculas, 1150 de 1150 candidatas
con puntaje). El cero venía del agrupamiento. `neg_fuse` agrupa por la lista `fz` de `vt_lists.json`,
y **`fz` tiene 49 entradas, no 25**: no es la fórmula por candidata de la lista final, es otra cosa.
Con esas etiquetas, **ningún grupo llegaba a dos candidatas puntuadas** y el bucle se saltaba todo.
Grupos reordenables: **0**.

Es el sexto caso de hoy del mismo patrón: un cero que parecía un resultado y era una tubería
desconectada.

## La fusión rehecha, agrupando por fórmula calculada con RDKit

Sobre las **12 moléculas limpias** que reciben puntaje (las demás ciegas están en np250):

| agrupamiento | grupos reordenables | listas que cambian | MRR | ΔMRR | IC 95 % | top-1 |
|---|---|---|---|---|---|---|
| `fz` de vt_lists (lo que hacía antes) | 0 | 0 | 0,36204 → 0,36204 | +0,00000 | [0, 0] | 0 / 0 |
| **fórmula calculada** | 17 | 12 | 0,36204 → **0,40370** | **+0,04167** | [+0,00000, +0,12500] | **1 ganado, 0 perdidos** |
| un solo grupo por lista | 12 | 12 | 0,36204 → 0,40278 | +0,04074 | [−0,00278, +0,12500] | 1 ganado, 0 perdidos |

Por subpanel: **ciead 0,43444 → 0,48444**; rypar se queda en 0,00000 (sus dos moléculas no tienen la
verdad en la lista, así que no hay nada que subir).

## Lo que esto vale de verdad, sin inflarlo

- **+0,04167 es la media sobre esas 12 moléculas, no sobre el panel.** Su aportación a las 357
  limpias es 12 × 0,04167 / 357 = **+0,00140**.
- El techo de un simulador **perfecto** sobre las ciegas del panel limpio es **+0,01279**
  (ver `g58a_ciegas.md`), así que esta fusión realiza alrededor del **11 %** de lo alcanzable.
- **En el test habría más margen:** las ciegas son **29 de 400 (7,25 %)** frente a 12 de 357 (3,4 %)
  aquí, así que el mismo efecto por molécula daría del orden de **+0,003** en el test. Es una regla de
  tres, no una medida.
- **Lo mejor del resultado no es la magnitud, es el signo:** gana 1 cabeza y **no pierde ninguna**, y
  el IC no baja de cero con el agrupamiento por fórmula. Es la única vía medida hoy que suma sin
  romper nada. Todo lo demás de la jornada ha cerrado en cero o en negativo.

## Recomendación

**Vale un envío.** B4 = A con `COV` ampliado a los cuatro aductos negativos y la fusión por grupo de
fórmula. Es un cambio de una sola palanca sobre la base puntuada de 0,532, ataca el 18 % de los
espectros del test que hoy ningún simulador puntúa, y en el panel no rompe nada.

**La advertencia obligatoria:** el panel ha predicho mal el signo antes. `59704742` medía +0,025 y
costó 0,049 en público. Esta vez el panel mide +0,0014 sobre 12 moléculas, lo cual es **poca
evidencia**, no mucha. Que no rompa nada es el argumento; la ganancia esperada es pequeña.
