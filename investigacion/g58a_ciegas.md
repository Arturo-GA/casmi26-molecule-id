# G58a: ¿merece la pena FIORA? El techo de las moléculas ciegas, y cuántas hay en el test de verdad

Medido el 2026-12-13 con `exp102/g58_techo.py` → `exp102/g58_techo.log`. Mismo método que cerró F57:
medir primero el techo de un oráculo, y solo entonces decidir si vale instalar la herramienta.

«Ciega» = molécula cuyos aductos quedan todos fuera de `COV = ('[M+H]+', '[M+Na]+')`, que es lo que
ICEBERG y GLACIER puntúan en nuestro pipeline. FIORA entraría justo ahí.

## Cuántas ciegas hay, y dónde

**En el panel de 607: 49 ciegas** (558 cubiertas). Sus aductos: `[M-H]-` 34, `[M+NH4]+` 16,
`[M+CH2O2-H]-` 11. De esas 49, **solo 15 están en las 357 limpias**; las otras 34 están en np250.

**En el test visible: 29 de 400 moléculas, el 7,25 %.** El reparto de aductos del test, por espectro:

| aducto | espectros |
|---|---|
| `[M+H]+` | 959 |
| `[M-H]-` | **193** |
| `[M+CH2O2-H]-` | **31** |
| `[M+Na]+` | 22 |
| `[M+NH4]+` | **4** |
| `[M+K]+` | **2** |
| `[M+Cl]-` | **2** |

O sea: **el 18 % de los espectros del test está en modo negativo**, y ni uno de ellos lo puntúan hoy
ICE ni GLACIER.

## El techo de un simulador PERFECTO sobre las ciegas

Se pone la verdad en el puesto 1 de las ciegas y se deja el resto intacto. Ningún simulador puede
pasar de esto.

| población | n | MRR | con oráculo | techo | moléculas sobre las que actúa |
|---|---|---|---|---|---|
| 607 completo | 607 | 0,65500 | 0,66637 | **+0,01136** | 43 |
| 357 limpias | 357 | 0,45540 | 0,46819 | **+0,01279** | 9 |
| **74 timsTOF** | 74 | 0,37991 | 0,37991 | **+0,00000** | **0** |
| np250 | 250 | 0,94003 | 0,94936 | +0,00933 | 34 |

Variante irreal, perfecto incluso donde la verdad **no** está en la lista (un simulador no puede
inventar candidatas, así que esto no es alcanzable): +0,02125 en 607 y +0,02959 en limpias.

## Lectura, con el límite por delante

**El +0,01136 del panel completo es casi todo np250**, que son moléculas memorizadas y ya en 0,94.
En las 74 timsTOF limpias el techo es **exactamente cero**, porque **ninguna de las 49 ciegas del
panel es a la vez limpia y timsTOF**.

**Y aquí está el límite, que es importante y no se puede tapar:** eso es una propiedad del panel, no
del test. En el test hay **29 moléculas ciegas de 400**, y el test es 100 % timsTOF, así que las 29
son ciegas **y** timsTOF. El panel simplemente no tiene ese caso, de modo que **nuestro panel no
puede medir el efecto que el simulador de negativos tendría sobre el test**. El cero de la fila
timsTOF no dice «no sirve»: dice «aquí no se puede ver».

Cota grosera para el test: si las 29 puntuaran hoy cero y pasaran al puesto 1, serían +0,0725. Si se
comportan como las ciegas del panel, ~+0,011. El rango real está entre esos dos, y **el panel no lo
puede estrechar**.

## Decisión

**No clono FIORA todavía.** Las 29 moléculas que FIORA atacaría son exactamente las mismas que ataca
la medición de negativos con ICE y GLACIER (`exp102/build_negmeas.py`, ampliando `COV` a `[M-H]-`,
`[M+Cl]-`, `[M+CHO2]-` y `[M+NH4]+`), que ya está corriendo en Kaggle y no necesita ni clonar ni
instalar nada nuevo. FIORA sería una segunda fuente para el mismo hueco.

**G58a queda en reserva, condicionada:** si la medición de negativos sale con señal, FIORA puede
sumar como segunda opinión; si sale sin señal, FIORA ataca un hueco que ya se demostró estrecho y no
vale las dos horas. El paso 1 de G58a, el coste de FIORA, **no se ha medido**: `fiora` y `fiora-ms`
no existen en PyPI, así que habría que clonar el repositorio de GitHub, y eso no lo he hecho.

**Lo que sí vale la pena anotar como línea nueva:** el 18 % de los espectros del test es modo
negativo y hoy no lo puntúa ningún simulador. Es el hueco más grande que tenemos identificado con un
número del test, no del panel.
