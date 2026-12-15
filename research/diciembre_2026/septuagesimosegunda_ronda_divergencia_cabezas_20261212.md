# Ronda 72 (parte 2) — Cuántas cabezas divergentes conviene tener

Fecha: 12-dic-2026. Pregunta del coordinador: con ~275 moléculas privadas, cuántos puestos 1
divergentes entre A y B conviene tener. Scripts: `divergencia_cabezas_sim.py` (primera pasada, con
un artefacto que explico abajo) y `divergencia_cabezas_sim2.py` (la buena).

## Primero, una corrección a mi propio modelo

La ronda 54 y la ronda 60 daban a A y a B **tiradas independientes** en las moléculas donde las
cabezas difieren. Eso no puede ser: si las dos cabezas son estructuras distintas, **como mucho una de
las dos es la verdad**. Los aciertos son mutuamente excluyentes, no independientes. Al corregirlo, el
valor de la divergencia deja de ser una ganancia casi gratuita y pasa a depender de un solo número
que todavía no tengo: la precisión de la cabeza de B **en las moléculas donde difiere de A**.

Llamo `a` a P(acierta A | cabeza divergente) y `b` a P(acierta B | cabeza divergente). En la
simulación fijo `a = 111/357 = 0,31092`, es decir que en las divergentes A se comporta como en el
panel; así el nivel de A es el mismo para todas las filas (E[A] = 0,4364 en todas) y lo único que
cambia es B. 275 moléculas privadas, sd 0,015, 2.500 repeticiones.

## Resultado

| b | k = 5 | k = 19 | k = 40 | k = 80 | k = 150 |
|---|---|---|---|---|---|
| 0,000 | +0,00017 | +0,00001 | 0 | 0 | 0 |
| 0,050 | +0,00037 | +0,00011 | +0,00001 | 0 | 0 |
| 0,100 | +0,00067 | +0,00037 | +0,00009 | +0,00001 | 0 |
| 0,200 | +0,00142 | **+0,00160** | +0,00149 | +0,00092 | +0,00053 |
| 0,311 (= a) | +0,00233 | +0,00433 | +0,00654 | +0,00907 | **+0,01230** |
| 0,400 | +0,00320 | +0,00766 | +0,01335 | +0,02428 | **+0,04190** |

(ganancia en MRR esperado de tener la pareja frente a tener solo A)

En probabilidad de bronce, la misma tabla:

| b | k = 5 | k = 19 | k = 40 | k = 80 | k = 150 |
|---|---|---|---|---|---|
| 0,000 | +0,002 | 0,000 | −0,002 | +0,001 | −0,001 |
| 0,100 | +0,011 | +0,007 | −0,002 | −0,001 | −0,001 |
| 0,200 | +0,024 | **+0,028** | +0,028 | +0,008 | +0,004 |
| 0,311 (= a) | +0,039 | +0,076 | +0,107 | +0,149 | **+0,194** |
| 0,400 | +0,052 | +0,127 | +0,217 | +0,388 | **+0,558** |

## Lectura

**No hay un número óptimo de cabezas divergentes: hay un umbral.** Todo depende de si la cabeza de B
es tan buena como la de A en el terreno donde difieren.

- **Si b < a** (la cabeza de B es peor donde difieren), la divergencia vale poco y **empeora al
  crecer**: con b = 0,10 el máximo está en k = 5 y a partir de k = 40 ya no vale nada. La razón es la
  ley de los grandes números: con muchas divergencias el déficit de B se acumula y B deja de ganar
  nunca. Si estamos en este cuadrante, las 19 cabezas actuales ya están en el óptimo o un poco
  pasadas, y el premio es de +0,0016 de MRR como mucho.
- **Si b ≈ a**, la divergencia es ruido puro y **más es mejor sin techo en este tramo**: k = 150
  daría +0,0123 de MRR y +0,194 de probabilidad de bronce. Sería, con diferencia, la palanca más
  grande de toda la campaña.
- **Si b > a**, aún más.

El cuadrante en que estamos no lo sé todavía. Lo que sí está medido es que **B gana en MRR total**:
+0,0155 [+0,0088, +0,0227] en las 357 limpias y +0,0077 en np250. Pero eso es MRR total, no
precisión de cabeza en las divergentes, y las dos cosas pueden ir en direcciones opuestas, porque B
sin STRAT también reordena los puestos 2 a 25. Experimentos está sacando la tabla
(`cabezas_divergentes_AB.md`: cuántas acierta A, cuántas B, cuántas ninguna, separando limpias de
np250). Con ese dato la respuesta queda cerrada.

## Lo que esto cambia de lo que ya dije

A Arturo le dije que marcar las dos finales a mano vale +0,055, cifra de la ronda 60 calculada con el
modelo independiente. Con el modelo corregido ese número va de **+0,001 a +0,076** según el
cuadrante, así que la magnitud queda en el aire hasta que llegue la tabla. **La acción no cambia**:
en todos los cuadrantes la pareja es mejor o igual que un solo envío, marcar a mano es gratis, y la
alternativa realista no es "solo A" sino "dos envíos del linaje A", que es la columna k ≈ 5. El valor
de marcar a mano es la diferencia entre la columna de k = 19 con B y la de k = 5 con un hermano de A:
**+0,037 si b ≈ a, y +0,004 si b ≈ 0,20**.

## Lo que no se puede hacer

Fabricar divergencia no sirve: la divergencia solo vale si las dos cabezas tienen evidencia
comparable. Poner la segunda candidata como cabeza en más moléculas es exactamente la propuesta O-2,
retirada en la ronda 54 porque el replay real midió p1 = 0,39 contra p2 = 0,13 en el decil de margen
más estrecho. Es decir, la divergencia fabricada cae justo en el cuadrante b ≪ a, donde la tabla dice
que no vale nada. La única divergencia útil es la que ya producen dos tuberías distintas de verdad.
