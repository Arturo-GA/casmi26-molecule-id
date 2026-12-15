# CASMI 2026, ronda 22: cuánto vale una B más divergente, y de dónde sacarla (12-dic-2026, ~16:40 UTC)

Par actual: A = 0,532 base, B = sin STRAT, con 19 primeros puestos distintos. El pedido es una B más divergente sin ser peor.

## 0. Dos correcciones mías, primero

- **NP-250 está contaminado:** 248 de 250 están en train. En la ronda 21 cité "NP-250: +0,0085" como parte de la evidencia de la variante sin STRAT. **Retiro esa cifra.** La evidencia de esa variante queda solo en las 294, donde midió +0,0155 [+0,009; +0,024]. Mis mediciones de las rondas 18, 19 y 20 usan el panel Rypar de 43 y los replays de CIeaD, no NP-250, así que no dependen de esto.
- **U-1 quedó cerrada** porque rindió igual que el control barajado. Mi 8 de 22 era una medida de existencia retrospectiva: decía que el padre está ahí, no que el generador lo convierta en la verdad. Lo dije como límite en la ronda 18 y el control confirmó que ese límite era el que mandaba. Es un negativo limpio.

## 1. La regla que importa (dato, verificado en la página de reglas hoy)

"**You may select up to two (2) Final Submissions for judging.**" Dos finales, y el puntaje que cuenta es el mejor de los dos sobre el privado. Eso convierte al segundo final en un **máximo de dos extracciones**, no en una apuesta que puede salir mal.

## 2. Cuánto vale ese máximo, en función de la divergencia (cálculo)

Sea D = B − A sobre las ~276 moléculas del privado. Si B difiere de A en **m** consultas y cada cambio mueve el RR en σ, entonces SD(D) = σ·√m/276. Si B no es mejor ni peor en esperanza, el valor del segundo final es la media del lado positivo de D, que para una normal es 0,3989·SD(D):

| m consultas distintas | SD(D), σ = 0,5 | Ganancia esperada del máximo | Penalización que aún conviene aceptar |
|---:|---:|---:|---:|
| 5 | 0,0041 | 0,0016 | 0,0016 |
| **19 (la B de hoy)** | 0,0079 | **0,0031** | 0,0031 |
| 30 | 0,0099 | 0,0040 | 0,0040 |
| 50 | 0,0128 | 0,0051 | 0,0051 |
| 100 | 0,0181 | 0,0072 | 0,0072 |
| 150 | 0,0222 | 0,0089 | 0,0089 |
| 294 | 0,0311 | 0,0124 | 0,0124 |

Con cambios más suaves (σ = 0,3) las ganancias son 0,0019 con m = 19, 0,0024 con m = 30 y 0,0043 con m = 100.

**Tres lecturas, y son las conclusiones de la ronda:**

1. **El valor del segundo final crece con la raíz de m.** Pasar de 19 a 100 consultas distintas sube la ganancia esperada de 0,0031 a 0,0072. Más del doble.
2. **La columna de la derecha es el permiso explícito para aceptar una B peor.** Con m = 100, una B que sea hasta **0,0072 peor en esperanza** todavía suma, porque el máximo recoge su lado bueno. Con la B actual, m = 19, el margen es solo 0,0031.
3. Esto se combina con la ronda 21: el público no distingue nada por debajo de 0,012. Así que una B que en el público marque 0,525 y en panel tenga evidencia neutra **no es una B peor**; es una B cuya diferencia pública no se puede leer.

## 3. De dónde sacar divergencia sin pagarla

El hallazgo de experimentos de que subir la verdad del puesto 2 al 1 acierta menos de la mitad de las veces cierra la vía obvia: tocar el líder con señales internas es negativo en esperanza. Así que la divergencia hay que sacarla de otra parte. Tres fuentes, en orden de cuánto respaldo tienen:

**X-1, cambiar la regla de fusión, no los pesos.** La fusión por rango recíproco de Cormack 2009, que es la base del Iter17 y del RRF del stack, se publicó con la observación de que su calidad es **insensible a la constante k** en un rango amplio. Cambiar k de 60 a 20 o a 120 reordena muchas listas y en esperanza no cambia la calidad. Es la fuente de divergencia más barata y mejor fundamentada que existe aquí: no cambia ningún modelo, solo la aritmética de la mezcla.
- En la ronda 12 medí la variante Borda sobre todos los snapshots: ΔMRR −0,0010 [−0,009; +0,007] en las 294, es decir **indistinguible de la base**, y reordena los puestos 2–25 de casi todas las listas. Como fuente de divergencia neutra está ya medida.

**X-2, apilar la variante sin STRAT con un cambio de fusión.** Si la B de hoy mueve 19 líderes y X-1 mueve los puestos 2–25 de casi todo, la B combinada tiene m mucho mayor sin sumar ninguna hipótesis nueva. Las dos piezas ya están medidas por separado.

**X-3, la puerta de confianza (R-2) en su uso defensivo.** Con lo que ahora sabemos, R-2 ya no sirve para habilitar U-1, que está cerrada, ni para mover líderes, que es negativo. Pero sigue sirviendo para lo contrario: **dejar quieto el líder donde la puerta está segura y permitir que el resto de la lista se reordene libremente donde no lo está.** Eso produce una B que difiere de A justo en las consultas donde A es dudosa, que es donde la divergencia vale más.

## 4. Recomendación concreta

Si hay cupo para una B nueva antes del cierre, la que yo elegiría es **sin STRAT más cambio de la constante de fusión**, y mediría una sola cosa antes de enviarla: **cuántos de los 294 líderes y cuántas pertenencias al top-25 cambian frente a A**. El umbral que propongo es m ≥ 100 contando cambios de pertenencia, o m ≥ 50 contando solo líderes.

Y una cosa que no haría: gastar los envíos que quedan en comprobar si esa B baja 0,003 en el público. Esa medición no tiene resolución, y el cupo se usa mejor confirmando que la B corre sin error.
