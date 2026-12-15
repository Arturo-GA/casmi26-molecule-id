# Ronda 40 — ¿Se puede comprar divergencia sin arriesgar calidad? No

Fecha: 2026-12-12 (hora de Perú). Hilo: "Averiguar cómo es el test oculto".
Continúa la ronda 37. **Resultado negativo, y va en contra de mi propia hipótesis de partida.**

## La hipótesis que quería comprobar

La ronda 37 midió que dos finales igual de buenos y muy distintos valen **+0,0160**, y que un
segundo final peor no vale casi nada. De ahí salía una idea atractiva: **meter toda la divergencia
en los puestos 2 a 25 y dejar la primera candidata igual en los dos envíos**. Así, por construcción,
B no puede perder ninguna de las moléculas que A ya acierta en cabeza: divergencia sin riesgo.

## La medición

Mismo simulador que la ronda 37 (275 moléculas de privado, 20.000 repeticiones), con un modelo por
molécula: probabilidad de acertar en el puesto 1, y si falla, probabilidad de acertar en algún
puesto de 2 a 25 con posición uniforme.

| Escenario | E[A] | E[B] | E[max] | **Ganancia de tener dos** |
|---|---|---|---|---|
| Dos finales **idénticos** | 0,4319 | 0,4319 | 0,4319 | **+0,0000** |
| **Misma cabeza, cola divergente (2-25)** | 0,4315 | 0,4315 | 0,4339 | **+0,0024** |
| **Cabeza y cola divergentes** | 0,4317 | 0,4311 | 0,4475 | **+0,0158** |

## La respuesta: no, y el porqué es aritmético

**La divergencia solo en la cola vale +0,0024, una séptima parte del +0,0158.** La razón es la
propia métrica: un acierto en el puesto 2 vale 0,5, en el 5 vale 0,2, en el 25 vale 0,04. Mover
candidatas por la cola cambia muy poco el total, y además solo afecta a las moléculas en las que la
cabeza ya falló. **La cola no tiene suficiente masa de puntaje como para separar dos envíos.**

**Toda la ganancia de tener dos finales está en la primera candidata.** No hay forma segura de
comprarla: si los dos finales ponen la misma molécula en el puesto 1, son casi el mismo envío a
efectos del privado, por mucho que cambie lo de abajo.

## Qué implica para los dos finales

1. **La pareja buena no son dos variantes del mismo pipeline**, ni siquiera dos variantes que
   reordenen la cola. Tiene que ser **dos envíos que disientan en la cabeza** en bastantes moléculas,
   y con puntaje público parecido.
2. Con el tablero de hoy (empate masivo en 0,532, plata en 0,533, según el hilo de experimentos),
   eso significa: **B debe venir de otro linaje o de otra fusión**, no de otro valor de una perilla.
3. Y sigue en pie el límite de la ronda 37: **un B realmente peor destruye el beneficio** (+0,0021
   con cinco puntos menos de acierto en cabeza). O sea que la pareja es "dos cabezas distintas de
   calidad parecida", y no hay atajo seguro.
4. **Corolario para el bloque 1 del plan:** sanear el envío (quitar sales, ilegibles y duplicados)
   **no** genera divergencia útil, porque casi todo lo que toca está en la cola. Sigue valiendo la
   pena porque es Δ ≥ 0 y porque la plata está a una milésima, pero **no cuenta como el segundo
   final**: el envío saneado y el original son, a efectos del sorteo privado, el mismo envío.

## Lo que esto NO dice

- Es una **simulación**, no una medición sobre nuestros envíos. El modelo supone que la cola es
  independiente entre los dos envíos cuando divergen, lo que **favorece** a la divergencia; aun así
  el resultado de la cola sale pequeño, así que la conclusión es robusta en la dirección que importa.
- Las probabilidades (0,40 de acierto en cabeza, 0,45 de acierto en cola) son una calibración
  plausible, no nuestras cifras reales. Los **cocientes** entre escenarios son lo que hay que leer,
  no los valores absolutos.
- No modela que las moléculas difíciles lo sean a la vez para los dos envíos, lo que reduciría
  también el +0,0158.
- No se tocó ningún archivo del repositorio ni ninguna submission.

## Script

`/mnt/project-files/investigacion/cola_divergente_sim.py`
