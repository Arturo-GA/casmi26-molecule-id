# Ronda 73 — Dos cierres y una inferencia que cambia el tamaño del premio

Fecha: 12-dic-2026. Datos de la PC vía el hilo de experimentos.

## Cierre 1 — Las 21 del pool: no es un problema de orden, y no hay regla posible

Experimentos barrió la profundidad del reordenador en D ∈ {25, 40, 60, 100, pool completo} sobre el
replay. Resultado: **en ninguna profundidad entra ninguna de las 21, no se pierde ningún top-1, y el
ΔMRR es exactamente 0,00000.**

La causa está identificada y no es el orden: **solo 4 de las 21 tienen algún puntaje almacenado**, y
otras 12 existen únicamente en `eng_lists`, que guarda SMILES y claves **sin ningún puntaje**. El
reordenador no las ve porque no hay nada que ordenar. Mi apuesta de la ronda 72.1 era correcta en lo
esencial: es cobertura y evidencia, no orden.

Esto **cierra la línea sin acción**, y cierra además una familia entera de ideas: *mirar más
profundo en el pool no vale nada*. Está medido a profundidad completa y el delta es cero exacto, no
pequeño. No pido a la PC el reparto de aductos de las 21, porque los rasgos solo servirían para
diseñar una regla de cola, y una regla de cola no puede ordenar candidatas que no tienen puntaje.
Puntuarlas sí las haría ordenables, pero eso es correr los puntuadores sobre candidatas nuevas: un
envío nuevo y cómputo de GPU para una bolsa de 2 a 3 milésimas, a dos días del cierre. No pasa la
puerta de la ronda 72.1 ni la de la ronda 70.

Consecuencia para el mapa de la ronda 71: los techos no cambian (las 21 nunca estuvieron contadas
dentro del 0,76190, que son las 272 verdades que sí están en la lista), pero la bolsa de +0,0588 de
las 21 queda marcada como **no alcanzable sin puntuarlas**, igual que las 64 ausentes lo están sin
catálogo nuevo.

## Cierre 2 — De dónde salen las 19 cabezas divergentes, y por qué eso agranda el premio

Dato nuevo y, creo, el más útil del día: **la etapa que configura STRAT reordena 351 de las 607
listas y no cambia ni un solo puesto 1.**

Si STRAT no toca ninguna cabeza, entonces las 19 cabezas en que A y B difieren **no las produce
STRAT**: las producen capas de más abajo que reaccionan a un orden distinto en los puestos 2 a 25
(las guardas del intercambio neuronal y la fusión leen posiciones, no solo estructuras). Es decir,
las 19 divergencias son un **efecto de segundo orden**, incidental, no una decisión de ninguna capa
que diga "esta cabeza es mejor".

Eso tiene una consecuencia directa sobre la tabla de la ronda 72.2. Allí todo dependía de
`b` = P(acierta B | cabeza divergente) frente a `a` = 0,31092:

- si las 19 divergencias son incidentales, **no hay razón para esperar que la cabeza de A sea mejor
  que la de B en ellas**, así que `b ≈ a`, que es justo el cuadrante bueno;
- y en ese cuadrante, con k = 19, la pareja vale **+0,0043 de MRR y +0,076 de probabilidad de
  bronce** frente a tener solo A, y **+0,037** frente a la alternativa realista de dos envíos del
  linaje A (columna k = 5).

**Esto es una inferencia, no una medición.** Lo que está medido es que STRAT no cambia cabezas; que
las 19 divergencias sean por tanto incidentales y que `b ≈ a` es mi lectura. Lo que lo resolvería es
una sola tabla: el replay de B sobre el panel, contando en cuántas de las 19 acierta A, en cuántas B
y en cuántas ninguna. Experimentos ya la pidió a la PC.

También dice que **gran parte de la ganancia de B (+0,0155 en limpio) viene de los puestos 2 a 25**,
no de las cabezas. Eso encaja con el mapa de la ronda 71, donde la bolsa de los puestos 3-25 son 25
milésimas de MRR y es la única que se ha movido con evidencia en toda la campaña.

## Lo que queda vivo

1. **Marcar a mano 59637501 y 59681180.** Sigue siendo lo único grande y gratis. Con la inferencia
   de arriba, el premio está en la parte alta del rango que di (+0,037 frente a dos del linaje A), no
   en la baja.
2. **AD-3**, con la puerta de la ronda 70 (+0,0125 de MRR en el grupo ciego).
3. Los puntajes de 59769045 y 59769056, con la advertencia sobre B′.

Todo lo demás de este hilo está cerrado.
