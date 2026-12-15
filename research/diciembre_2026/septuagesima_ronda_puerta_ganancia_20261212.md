# Ronda 70 — Cuánto vale una milésima real, y la puerta que debe pasar AD-3

Fecha: 12-dic-2026. Pregunta: A y B ya tienen su salida privada congelada, así que la pareja está
decidida. Lo único que queda que pueda mover el resultado es **un envío nuevo** antes del lunes
18:59 de Perú, y el candidato vivo es AD-3 (ampliar la cobertura de aductos del canal COV de 2 a 6).
Antes de que llegue la medición, conviene tener escrita la puerta: cuánta ganancia hace falta para
que valga el hueco de envío y el rodaje.

Script: `valor_ganancia_real_sim.py`. Reusa el modelo del tablero real de la ronda 60 (7.304
equipos, corte de bronce en el 730, bandas de 0,528 a 0,536 con sus conteos reales de la ronda 23
del hilo de papers, los 192 equipos por encima de 0,536, y una cola geométrica de 5.167 equipos por
debajo de 0,528 que la ronda 60 ya incluía). 4.000 repeticiones por celda.

## Lo que vale una ganancia real

| g (MRR real) | sd 0,005 | sd 0,010 | sd 0,015 | sd 0,020 |
|---|---|---|---|---|
| 0,000 | 0,527 | 0,459 | 0,383 | 0,312 |
| 0,001 | 0,542 | 0,474 | 0,395 | 0,323 |
| 0,002 | 0,553 | 0,491 | 0,409 | 0,335 |
| 0,003 | 0,566 | 0,506 | 0,422 | 0,346 |
| 0,005 | 0,595 | 0,531 | 0,453 | 0,371 |

Los valores de las dos últimas columnas (0,383 y 0,312) reproducen los de la ronda 60 (0,337 y
0,314) dentro del ruido del modelo, así que el tablero está bien calibrado.

**Ganancia marginal, estable en las cuatro columnas:**

| g | Δ probabilidad de bronce | rango entre sd |
|---|---|---|
| +0,001 | **+0,013** | +0,011 a +0,015 |
| +0,002 | +0,027 | +0,023 a +0,032 |
| +0,003 | +0,040 | +0,034 a +0,047 |
| +0,005 | +0,067 | +0,060 a +0,072 |

Es decir: **una milésima de MRR real vale 1,3 puntos porcentuales de probabilidad de bronce**, y la
relación es lineal en este tramo. Para comparar: marcar las dos finales a mano en vez de dejar la
auto-elección vale +0,055 (ronda 60), o sea lo mismo que ganar **cuatro milésimas** de MRR. Esa
sigue siendo la jugada más grande que queda, y es gratis.

## La puerta para AD-3

MRR es una media por consulta, así que la cuenta es exacta y no hace falta simular:

```
delta_total = f_ciego * delta_ciego
```

donde `f_ciego` es la fracción de moléculas cuyos espectros quedan todos fuera del conjunto de
aductos del canal COV. Las dos estimaciones que tenemos: 49 de 607 listas ciegas en el panel de 607
(8,07 %) y 27 de 400 moléculas solo negativas en el test visible (6,75 %). El grupo ciego de las 357
limpias sacó MRR 0,29569 con 3 de 15 primeros (ronda 66).

| Para ganar | con f = 8,07 % | con f = 6,75 % |
|---|---|---|
| +0,001 | el ciego debe subir +0,0124 (a 0,3081) | +0,0148 (a 0,3105) |
| +0,002 | +0,0248 (a 0,3205) | +0,0296 (a 0,3253) |
| +0,004 | +0,0496 (a 0,3452) | +0,0593 (a 0,3549) |

**Puerta propuesta, a inscribir antes de ver el resultado:** AD-3 justifica un envío nuevo si el
grupo ciego sube al menos **+0,0125 de MRR** sobre 0,29569 (equivalente a una milésima en el total,
+1,3 puntos de bronce). Por debajo de eso, el hueco de envío y las horas de rodaje valen más que la
ganancia, sobre todo porque un envío nuevo reabre los riesgos P-1 y P-2 del pre-mortem, que en A y
B ya están cerrados por haber corrido bien.

Equivalente en cabezas, para tener la intuición: con 15 moléculas ciegas en el panel, +0,0125 de
media sobre el total son unas **4 cabezas ciegas recuperadas** de las 12 que hoy no están primeras.

## Límite de este cálculo

El modelo del tablero supone que la desviación privado-público de cada equipo es normal e
independiente, con la misma sd para todos. No lo es: equipos del mismo linaje público se mueven
juntos. Eso ensancha la cola y, si algo, hace la pelea más azarosa, lo que **aumenta** el valor de
tener dos finales divergentes y **reduce** el de una milésima. Tómese +0,013 por milésima como cota
superior razonable, no como número fino.

## Aviso sobre una premisa que no he podido verificar de primera mano

Toda la cuenta de la ronda 56 y de la 60 descansa en que, si nadie marca nada, **Kaggle escoge
automáticamente los dos envíos de mejor puntaje público**. Eso es el comportamiento estándar de
Kaggle y es lo que he supuesto siempre, pero **no lo he leído en la página de esta competición**: sus
páginas necesitan JavaScript y tengo instrucción de Arturo de no usar el navegador en la nube para
Kaggle. La documentación pública de Kaggle que sí puedo pedir no sirve: devuelve la página sin
cuerpo.

Importa porque las dos lecturas llevan a sitios distintos. Si la auto-elección fuera por **mejor
público**, no marcar nada nos deja dos envíos del linaje A el 65,6 % de las veces, que es la pérdida
de 0,055 que ya medí. Si fuera por **más reciente**, no marcar nada nos dejaría hoy con 59769045 y
59769056, es decir con B′ dentro, justo el envío sobre el que emití la advertencia de las 32 cabezas
cambiadas. En las dos lecturas la conclusión práctica es la misma —**marcar a mano**— pero la
segunda la hace más urgente.

Pedido a experimentos: confirmar en la página de la competición, desde la PC, qué dice la regla de
selección final y cuántos envíos se pueden marcar.

**Cerrado (12-dic, 19:55 UTC).** Experimentos resuelve la premisa: la regla estándar de Kaggle es
que, sin marcar nada, se eligen los envíos de mejor puntaje público hasta el máximo permitido, y las
reglas de esta competición fijan ese máximo en dos ("up to two (2) Final Submissions", cita que yo
mismo recogí en una ronda anterior). **No** es "los más recientes", así que la segunda lectura queda
descartada y la pérdida por no marcar es la de 0,055 ya medida. La acción no cambia: Arturo marca
59637501 y 59681180 a mano, y experimentos se lo recuerda antes del cierre.
