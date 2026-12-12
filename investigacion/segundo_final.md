# El segundo final: recomendación 59681180 (sin STRAT)

**12-dic-2026 · medición en CPU, 0 envíos, 0 GPU · `exp102/f1.py`, salida en `exp102/f1.log`**

## La tabla

MRR@25 medido sobre las **357 moléculas sin fuga** del panel (p294 + p63). np250 queda fuera a
propósito: **248 de sus 250 verdades están en el train oficial**, así que mide memoria, no habilidad.

| Envío | Puntaje público | MRR en las 357 limpias | Δ vs base | Cabezas distintas de la base (607 / 357 limpias) | Réplica |
|---|---|---|---|---|---|
| **59637501** base 0.532 | **0,532** | 0,44106 | — | — | exacta (`w_base`) |
| **59681180** sin STRAT | 0,529 | **0,45660** | **+0,0155** | **19 / 14** | exacta (`w_nostrat`) |
| 59637508 cola sin cabeza | 0,532 | — | — | — | no hay |
| 59724575 VT en todas | 0,531 | −0,0199 (etapa VT) | **−0,0199** | 10 / 10 | reconstrucción |
| 59721959 VT c=0,5 | 0,530 | −0,0056 (etapa VT) | −0,0056 | 41 / 25 | reconstrucción |
| 59724571 VT c=0,5 en todas | 0,529 | −0,0273 (etapa VT) | −0,0273 | 64 / 45 | reconstrucción |
| (sin VT, nunca enviado) | — | 0,46823 | +0,0272 | 28 / 23 | exacta (`w_novt`) |

Dos clases de contraparte local, y **no valen lo mismo**:
- **Réplicas exactas:** `w_base` es 59637501 y `w_nostrat` es 59681180, misma configuración y pipeline
  completo. Sus números son directamente comparables.
- **Reconstrucciones de la VT:** los tres envíos de VT se diferencian de la base **solo** en la regla de
  fusión de la VT, así que re-correr esa etapa offline da el **delta** correcto entre ellos, pero el MRR
  absoluto corresponde al estado previo a FRNet y a la cola, no al archivo enviado. Las capas posteriores
  podrían amortiguar esos deltas; por eso van marcados.

## La recomendación: 59681180

Con el criterio que pediste — **máxima divergencia en el puesto 1 sin perder más de 0,003 en lo limpio** —
59681180 gana sin discusión:

- **Divergencia real:** 19 cabezas distintas de la base en las 607, **14 en las 357 limpias**. No es un
  envío casi idéntico.
- **No pierde en lo limpio: gana.** +0,0155, cinco veces el margen de 0,003 que fijaste, y en la
  dirección buena.
- **Los tres envíos de VT incumplen el límite:** −0,0056, −0,0199 y −0,0273. El que más divergencia de
  cabeza tiene (59724571, 64 cabezas) es también el que más pierde.

Esto **corrige** la recomendación que te había dado antes, cuando propuse 59724575 (0,531) como B. Ese
consejo se apoyaba solo en el puntaje público. Al medir sobre la parte limpia del panel se da la vuelta:
la divergencia de 59724575 viene precisamente de candidatas de la VT que la parte limpia considera
peores.

## La tensión que hay que ver con los ojos abiertos

En las 357 limpias, **quitar STRAT mejora (+0,0155) y quitar la VT mejora más (+0,0272)**, pero en el
tablero público las dos cosas **empeoran**: 0,529 sin STRAT, y 0,478 el envío que quitaba ambas. El panel
y el tablero **se contradicen en la dirección**, no solo en la magnitud.

Por eso A y B deben ser exactamente estas dos y no otras:
- **A = 59637501 (0,532)**, lo que el tablero público prefiere.
- **B = 59681180 (0,529)**, lo que el panel limpio prefiere, y que además difiere en 19 cabezas.

Las dos finales cubren las dos hipótesis opuestas sobre qué mide el test oculto. Si el privado se parece
al público, A aguanta; si se parece a los paneles de literatura limpios, B aguanta. Elegir dos envíos que
solo se diferencien en la cola sería desperdiciar la segunda plaza.

## La columna del test visible: no se puede llenar con estos archivos, y lo digo en vez de inventarla

Descargué la salida de los cuatro kernels (`casmi26-0532-iter17-frnet-exp19tail`,
`casmi26-0532-vt-all`, `casmi26-0532-vt-c05-all`, `casmi26-0532-vt-all-tf`) para medir la divergencia
directamente sobre el test real. Lo que llegó **no son los archivos puntuados**:

| Comparación con la base | Moléculas comunes | Cabezas distintas | Listas distintas |
|---|---|---|---|
| 59724575 VT todas (público 0,531) | 400 | **0** | **0** |
| 59724571 VT c05 todas (público 0,529) | 400 | 1 | 1 |
| vt-all-tf (nunca enviado) | 400 | 2 | 12 |

**Corrección de una conclusión mía anterior.** Primero escribí que este 0/0 era «imposible», razonando
que 59724575 puntuó 0,531 contra 0,532 de la base y que por tanto sus archivos tenían que diferir. **Eso
era un error de razonamiento sobre cómo puntúa una competición de código:** el archivo que se puntúa lo
**recalcula Kaggle sobre el test oculto** al enviar, mientras que estas 400 moléculas son las de
`sample_submission.csv`, el test visible. Dos brazos pueden coincidir exactamente en las 400 visibles y
diferir en el oculto, que es donde sale el 0,531 contra 0,532. **Así que el 0/0 es perfectamente posible
y lo anoto como tal.**

Lo que no cambia es la utilidad de la columna: si los dos brazos coinciden en las 400 visibles, esta
medición **no distingue** divergencia, y por eso **la columna sigue vacía** — no por contradictoria, sino
por poco informativa. La divergencia que sí está medida, con réplicas exactas del pipeline completo, es
la del panel de la tabla de arriba: 19 cabezas de 607 para 59681180. 59637508 no tiene réplica local, así
que no entra con números.

**Y una consecuencia operativa que casi costó caro:** los vigilantes de envío validaban exigiendo «al
menos 500 filas», pensando que un CSV de 400 era un subconjunto recortado. **Con 400 moléculas en
`sample_submission.csv`, esa regla habría bloqueado todos los envíos.** Está corregida: ahora validan con
`exp102/validar_envio.py`, que comprueba el conjunto exacto de `molecule_id`, la ausencia de celdas
vacías, entre 1 y 25 SMILES por fila y que todos parseen con RDKit.

## Reproducir

```powershell
cd C:\Users\MSI\Documents\KAGGLE\CASMI\exp102
& 'C:\Users\MSI\Documents\Codex\Proyectos\casmi26-molecule-id\.venv\Scripts\python.exe' -B -W ignore f1.py
```
