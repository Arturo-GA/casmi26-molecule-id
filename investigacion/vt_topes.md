# A+VT×2 no se puede construir: el generador no tiene tope de semillas ni de propuestas

Leído el 2026-12-13 con `exp102/vt_topes.py` → `exp102/vt_topes.log`, sobre
`exp98/kernels/arm1/casmi26-0532-iter17-frnet-exp19tail.ipynb`, que es el notebook enviado como
`59637501` (A). 42 celdas de código.

## Lo que hay en la capa de análogos (celda 31)

**No existe ninguna constante de número de semillas ni de número de propuestas.** El generador está
acotado **por tiempo de reloj**, no por conteo:

| constante | valor | qué hace |
|---|---|---|
| `ANALOG_MAX_HOURS` | **6,5** | hora de sesión a la que la capa se detiene |
| `ANALOG_END_HOURS` | **7,25** | pasada esa hora, no empieza moléculas nuevas |
| `ANALOG_LOOP_CAP_S` | **2700** | tope de reloj del bucle por molécula |
| `ANALOG_DUMP_K` | **200** | candidatas conservadas por molécula |
| `ANALOG_SLOTS` | `(2, 4, 6)` | puestos que reciben los mejores análogos |
| `ANALOG_DIRECT_TAU` | 0,80 | con coincidencia directa de biblioteca (clase 1), se respeta la lista |
| `ANALOG_MODE` | `'dump'` | solo registra candidatas; las lee después la celda de acuerdo VT |
| `ANALOG_KEEP_LEADER` | False | el primer puesto del pipeline sí puede moverse |

**Consecuencia directa: el experimento externo no se puede replicar.** «15→30 semillas» y «300→900
propuestas» son parámetros que **en nuestro código no existen**. El único análogo conceptual es
`ANALOG_DUMP_K = 200`, que no es un presupuesto de generación sino cuántas candidatas se guardan, y
subirlo no genera más propuestas: solo conserva más de las ya generadas.

Duplicar el presupuesto real significaría subir los topes de **tiempo**, y eso lleva al segundo
problema.

## El margen de tiempo: no se puede medir con lo que tengo, y los indicios dicen que no hay

El pipeline tiene **ocho guardas de sesión** escalonadas justo por debajo del límite de 9 h de Kaggle:

```
P5_TAIL_SESSION_S   8,00 h      APRIOR_SESSION_S   8,65 h
FR325_SESSION_S     8,20 h      NPX_SESSION_S      8,72 h
N1C_DL1_SESSION_S   8,20 h      UNIQ_SESSION_S     8,75 h
ANALOG_END_HOURS    7,25 h      E180X_SESSION_S    8,80 h
                                C2_START_MAX_H     8,80 h
```

más presupuestos de etapa que suman mucho por sí solos: P5 5400 s, FR325 2400 s, N1C-DL1 1800 s,
UNIQ 1800 s, APRIOR 1500 s, NPX 1200 s, UNIQ-FP 1200 s.

**Lo que mide la corrida de commit de A no sirve para esto.** `v43_execution_receipt.json` da
`notebook_elapsed_seconds = 1168,3`, o sea **19,5 minutos**, y `session_left_s = 28552,8`, o sea que
quedaban 7,93 h sin tocar. Pero esa corrida **procesó 12 moléculas, no 400** (es la firma normal de
toda corrida de envío, ver `etapas_c.md`), así que **no dice nada del coste del test oculto**. C, que
sí corrió completa en Kaggle, da `notebook_elapsed_seconds = 1168,3` también — mismo caso.

Así que **la respuesta honesta es que no tengo el dato**: en ningún artefacto local hay una corrida de
400 moléculas con su reloj. Lo que sí dice el código es que **sus autores esperaban necesitar hasta
8,80 de las 9 h** — si sobrara tiempo, esas guardas no estarían escalonadas al minuto. Asumir margen
para duplicar la capa más cara sería apostar contra el único indicio disponible.

> **Añadido el 2026-12-13, y zanja la cuestión.** El dato que faltaba sí existe, y está en el propio
> comportamiento de Kaggle: **el reenvío ejecuta el notebook completo sobre el test oculto, y A tarda
> más de 8 h en hacerlo.** Es por eso que `59769045` y `59769056` llevaban siete horas en PENDING, que
> yo había leído como una avería. No lo era: **es el reloj real de una corrida de 400 moléculas.**
>
> Con eso, lo de arriba deja de ser un indicio y pasa a ser una medición: **A consume más de 8 de las
> 9 h disponibles**, exactamente como anuncian sus ocho guardas de sesión. **No hay margen**, y
> cualquier aumento de presupuesto en la capa de análogos —la más cara del pipeline— tiene
> posibilidades reales de pasarse del límite y perder el envío. La decisión de no preparar A+VT×2 se
> sostiene ahora por dos razones independientes, y la segunda es la fuerte.

## Decisión

**No preparo A+VT×2.** No por falta de ganas de medirlo, sino porque:

1. **Los parámetros que el experimento externo duplica no existen aquí.** Cualquier «×2» que yo
   escribiera sería una invención mía con el nombre de otra cosa, y mediría una variante distinta de
   la que dio ese +0,020.
2. **El único tope que sí podría subir es de tiempo**, dentro de un pipeline cuyas propias guardas
   declaran que espera consumir 8,8 de 9 h. El modo de fallo no sería un MRR peor: sería **que el
   kernel no termine y el envío se pierda**, gastando un cupo a cambio de nada.
3. Y el panel ya nos ha mentido hoy en el signo dos veces (`b4_negativos.md`, `np250_orden.md`), así
   que una medición de panel no justificaría el riesgo aunque saliera a favor.

**Lo que sí se puede hacer, si se quiere seguir esta vía:** medir primero una corrida completa de 400
moléculas y conocer el reloj real. Eso es una corrida de Kaggle entera, y hoy quedan 4 cupos. Mi
recomendación es no gastarlo en una medición de tiempo.
