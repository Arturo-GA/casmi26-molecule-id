# Ronda 60 — P(medalla) corregida: sin empate protector y sin puestos muertos

Fecha: 2026-12-12. Scripts: `medalla_sin_empate_sim.py`, `pareja_medalla_sim.py`.

## Retiro la ronda 58

Experimentos corrigió sus dos premisas y las dos eran mías:

1. **Los 50 puestos muertos no existen.** La medición de hoy
   (`investigacion/relleno_ventana_corta.md`) da 0 de 15.175 puestos fuera de la ventana de masa,
   y de la limpieza de listas quedan **4 listas con menos de 25 candidatas y 1 duplicado**, cero
   sales, cero ilegibles, cero vacías. Rellenar esas 4 es Δ ≥ 0 pero vale del orden de 0,0001.
2. **Kaggle ordena por el puntaje completo, no por el redondeado a tres decimales.** Los 1.035
   equipos que muestran 0,532 no están empatados de verdad, así que **no hay bloque protector** y
   nuestro 637 viene de decimales, no de antigüedad.

Por tanto **retiro el titular de la ronda 58** ("P = 0,863 de pasar del 637 al 423"). Era
aritmética correcta sobre dos premisas falsas. Lo que sobrevive es lo cualitativo: lo que puede
perder sale caro, y tener dos finales distintos suma.

## P(medalla) rehecha

7.304 equipos con los puntajes repartidos *dentro* de cada escalón de 0,001 (no en su centro),
nuestro puesto público 637, bronce en el 730, privado = público + desviación propia:

| sd privado-público | solo A | A + B | ganancia |
|---|---|---|---|
| 0,005 | 0,308 | 0,363 | +0,054 |
| 0,010 | 0,280 | 0,335 | +0,055 |
| 0,015 | 0,283 | 0,337 | +0,054 |
| 0,020 | 0,261 | 0,314 | +0,053 |

**P(medalla) con A solo es ~0,28, no ~0,50.** Y si la ventaja de B en el panel se traslada
(+0,002 en el privado), A + B sube a **0,382**, o sea **+10,6 puntos** sobre A solo.

## La pareja, en puntos de medalla

Misma maquinaria, comparando A + B con B + una variante de B, según la ventaja **real** de B:

| ventaja real de B | A + B | B + B' | diferencia |
|---|---|---|---|
| −0,004 | 0,289 | 0,225 | **−0,064** |
| −0,002 | 0,315 | 0,297 | −0,018 |
| 0,000 | 0,343 | 0,367 | +0,024 |
| +0,002 | 0,398 | 0,445 | +0,047 |
| +0,004 | 0,449 | 0,515 | +0,066 |

El punto de indiferencia está en una ventaja real de ≈ **−0,001**. Es decir: **A solo vale la pena
como seguro si uno cree que el panel no solo no se traslada, sino que se invierte.** Pero ojo, con
dos salvedades que lo dejan en empate práctico:

- La columna B + B' supone que existe una fuente de divergencia **gratis**. La que propuse
  (intercambiar por margen) está medida y refutada; la de los empates exactos (ronda 55) está
  pendiente. **Sin fuente gratis, esa columna no se puede construir** y A + B es lo que hay.
- Si B es peor de verdad por 0,004, cambiar a B + B' cuesta 6,4 puntos de medalla. A es el seguro
  contra exactamente eso.

## Lo que queda en pie

1. **P(medalla) ≈ 0,28 con A solo, ≈ 0,34 con A + B.** Tener dos finales distintos y marcarlos a
   mano vale ~5,5 puntos, y hasta 10,6 si el panel tiene razón sobre B.
2. **La higiene de listas está agotada**: 4 listas cortas y 1 duplicado, del orden de 0,0001.
   Queda abierta solo la clase de duplicados que la clave plana no ve (ronda 59).
3. **Lo que puede perder sigue siendo carísimo**: con esta densidad, −0,002 son cientos de puestos.
