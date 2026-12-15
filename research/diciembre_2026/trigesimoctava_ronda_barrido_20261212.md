# Ronda 38 — Barrido de mejoras ya medidas con intervalo enteramente positivo

Fecha: 2026-12-12. Todo de ficheros del repo. Script: `r38_barrido/sweep.py`.

## 1. Por qué este barrido

La ronda 37 cambió el criterio: cualquier mejora real, aunque sea de 0,002, vale puntos
porcentuales de medalla, y no hace falta que se vea en el leaderboard público. Con ese criterio,
toca volver a mirar lo que ya está medido y se descartó por pequeño o por intervalo ancho.

Barrí los 45 informes `RESULTADOS.md` de la tanda del 8 de diciembre buscando intervalos de
confianza **enteramente positivos** (los dos extremos por encima de cero). Hay solo tres.

## 2. Los tres

| Dónde | ΔMRR | IC95 | Qué es |
|---|---|---|---|
| `RESULTADOS_20261208.md` (exp64) | **+0,02942** sobre el replay 0,531 en 294 consultas | **[+0,01328, +0,04874]** por esqueleto | La combinación completa, "la prioridad de envío" del 8-dic |
| `RESULTADOS_20261208.md` (exp64 ponderado) | +0,02908 | [+0,00554, +0,06380] por familia | El mismo exp64, ponderado por parecido con los ejemplos públicos de Enveda |
| `exp63/RESULTADOS.md` | — | [+0,00151, +0,01031] | Corrección por donantes en 1 600 consultas de Enveda-180, **descartada** porque no se reprodujo en los productos naturales retenidos |

Todo lo demás de esa tanda tiene intervalos que cruzan cero. Es un dato en sí: después de 82
experimentos, solo una línea quedó con un intervalo limpio.

## 3. exp64 en detalle, de `exp64/results.json`

El brazo completo es `actual_ice_tail_frnet`. Sobre las 294 consultas de los tres paneles:

| Comparador | ΔMRR | Listas cambiadas | Primeros ganados / perdidos | Cobertura perdida |
|---|---|---|---|---|
| base 0,531 | **+0,02602** | 95 | 17 / 6 | **0** |
| solo exp19 (ICEBERG+ISDB) | +0,01190 | 26 | 10 / 5 | 0 |
| solo FRNet | +0,00901 | 76 | 6 / 3 | 0 |
| **control con espectro donante** | **+0,00624** | 19 | 6 / 3 | 0 |

Por panel, frente a la base: Rypar +0,03295 (MRR 0,28246 → 0,31540, top-1 10, 3 ganados y 1
perdido), CIeaD +0,02519 (0,45487 → 0,48006, top-1 72, 11 ganados y 4 perdidos), Myco +0,02344.
**Cero pérdidas de cobertura en los tres.**

**El límite, y es grande**: contra el control con espectro donante la diferencia baja a
**+0,00624** en las 294, y el informe dice que ese intervalo toca cero. Es decir, cerca de tres
cuartas partes de la ganancia **no depende del espectro de la consulta**. Es exactamente lo que
midió la auditoría externa de la ronda 32 (7,87 % de R@1 sin espectro, 13,75 % con un espectro
medio) y lo que midió el otro hilo con la celda de Codex, ahora cuantificado en nuestros propios
paneles limpios.

## 4. La pregunta que hay que contestar, y no la puedo contestar yo

`CIERRE_20261208.md` dice: *"La tanda terminó sin enviar una predicción nueva al leaderboard"*, y
el 8-dic exp64 figuraba como la prioridad de envío. Entre el 8 y el 12 pasaron el 0,531 y el
0,532, así que lo más probable es que exp64 **ya esté incorporado**: en el kernel vendido veo
`cell_20.py` cargando pesos de `FRNet`, la etapa `FR325` (FRNet en los puestos 3 a 25) y
`APEX_EXTLIB`, que suena a la inserción en cola.

Pero no puedo confirmarlo leyendo el kernel, porque los nombres no se corresponden uno a uno.
La pregunta concreta:

> ¿La combinación `actual_ice_tail_frnet` de exp64 está completa dentro del 0,532 actual,
> incluida la **inserción en cola por consenso ICEBERG + ISDB**, o solo entró la parte de FRNet?

Si solo entró FRNet, queda sin cobrar la diferencia de **+0,01190** que exp64 midió sobre exp19
solo y, más al grano, la parte de inserción en cola que recuperaba omisiones sin perder nada. Con
la aritmética de la ronda 37, +0,012 reales mueven la probabilidad de medalla de 30-50 % a
62-92 %. Si ya está dentro, esto se cierra en una línea y no se pierde tiempo.

## 5. Lo que no sé

- No sé si `APEX_EXTLIB` es la inserción en cola de exp64 o otra cosa.
- El +0,026 se midió contra la base **0,531**, no contra el 0,532 actual. Parte de esa ganancia
  puede ser justamente lo que llevó de 0,531 a 0,532, en cuyo caso ya está cobrada y no queda
  nada.
- El control con donante dice que la mayor parte de la ganancia no viene del espectro. Eso no la
  invalida para el privado, pero sí significa que **no nos diferencia** de los 1 035 equipos del
  empate si ellos tienen el mismo prior de catálogo.
- El barrido solo busca intervalos escritos con el formato `[x, y]` en los `RESULTADOS.md`; si
  algún informe los escribe de otra forma, se me escapó.
