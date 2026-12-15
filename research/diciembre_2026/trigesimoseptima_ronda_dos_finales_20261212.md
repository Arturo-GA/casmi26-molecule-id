# Ronda 37 — Qué dos envíos finales elegir

Fecha: 2026-12-12 (hora de Perú). Hilo: "Averiguar cómo es el test oculto".
Continúa la ronda 19 (riesgo del privado). Simulación propia, 20.000 repeticiones.

## El planteamiento, que no es el que parece

Kaggle se queda con **el mejor de los dos finales** en el privado. Entonces lo que hay que maximizar
no es la media de cada envío, sino **E[max(A, B)]**. Y ahí la pregunta no es "¿cuáles son mis dos
mejores envíos?", sino **"¿cuánto se parecen entre sí?"**: dos envíos casi idénticos dan dos tiradas
casi idénticas, y tener dos no sirve de nada.

## La simulación

~400 moléculas, de las que **275 en el privado** (mismo supuesto de la ronda 19). Por molécula se
sortea el rango recíproco: probabilidad de acertar en el puesto 1, probabilidad de acertar en algún
puesto de 2 a 25, o cero. Dos envíos que comparten pipeline **solo difieren en las moléculas que
toca el cambio**: eso se modela con el número de moléculas en las que difieren. Base calibrada a un
MRR privado de ≈ 0,505.

| Escenario | E[A] | E[B] | **E[max]** | Ganancia de tener dos |
|---|---|---|---|---|
| Dos envíos **idénticos** | 0,5055 | 0,5055 | 0,5055 | **+0,0000** |
| Difieren en **5** moléculas, B igual de bueno | 0,5054 | 0,5055 | 0,5076 | +0,0022 |
| Difieren en **25**, B igual de bueno | 0,5054 | 0,5055 | 0,5103 | +0,0049 |
| Difieren en **75**, B igual de bueno | 0,5054 | 0,5053 | 0,5137 | +0,0083 |
| Difieren en **las 275**, B igual de bueno | 0,5052 | 0,5053 | **0,5212** | **+0,0160** |
| Difieren en 25, B algo **peor** (−0,05 en p₁) | 0,5054 | 0,5009 | 0,5083 | +0,0029 |
| Difieren en 75, B algo peor | 0,5052 | 0,4918 | 0,5085 | +0,0033 |
| Difieren en 275, B algo peor | 0,5052 | 0,4551 | 0,5073 | +0,0021 |
| Difieren en 75, B bastante peor (−0,10) | 0,5052 | 0,4779 | 0,5061 | +0,0009 |
| Difieren en 275, B bastante peor | 0,5049 | 0,4052 | 0,5050 | **+0,0001** |

## Lo que dice

1. **Dos finales que solo se diferencian en una perilla no valen nada.** Si el segundo cambia 5
   moléculas, la ganancia es +0,0022; si cambia 25, +0,0049. Gastar los dos finales en dos variantes
   del mismo envío es tirar el segundo.
2. **La divergencia es lo que paga, pero solo si la calidad se mantiene.** Dos envíos igual de
   buenos y completamente distintos valen **+0,0160**, que en este leaderboard es la diferencia entre
   varios puestos. Es, con diferencia, el mayor número que ha salido en todas mis rondas.
3. **Un segundo envío peor destruye casi todo el beneficio de la divergencia.** Con solo 5 puntos
   porcentuales menos de acierto en cabeza, el +0,0160 se cae a +0,0021; con 10 puntos menos, a
   +0,0001. **Un final peor no es una apuesta: es un final desperdiciado.**
4. El punto dulce con un segundo envío ligeramente peor está en la **divergencia media** (+0,0033 con
   75 moléculas), no en los extremos. Si B es peor, conviene que se aparte de A en una parte del
   problema, no en todo.

## Recomendación

**No elegir los dos mejores del leaderboard público si son el mismo pipeline con otra perilla.**
La pareja que maximiza la esperanza es:

- **A, el seguro:** el mejor envío actual **más los arreglos que no pueden perder** (C-13 vaciar
  puestos muertos, C-11 fragmento mayor, C-1/C-2 rellenar huecos, V-1 ninguna fila que falte).
  Todos son Δ ≥ 0 por construcción, así que no bajan la calidad de A.
- **B, el divergente, pero no el peor:** el que cambie **muchas moléculas** respecto de A
  manteniendo un puntaje público parecido. Si hay que escoger entre "B cambia 200 moléculas y saca
  0,003 menos en público" y "B cambia 20 y saca lo mismo", la simulación dice que **el primero es
  mejor apuesta**, porque 0,003 público entra dentro del ruido (ronda 19: la desviación típica de la
  diferencia entre dos envíos que difieren en 50 moléculas es 0,0119) y la divergencia sí es real.

El número de moléculas en que dos envíos difieren **es medible directamente** comparando sus
`submission.csv`: es un `diff` de la primera candidata por fila. Es la métrica que hay que mirar
para elegir, y no la estoy viendo en ningún sitio del proyecto.

## Lo que esto NO dice

- **Es una simulación, no una medición.** El modelo por molécula (acierto en cabeza / acierto en
  cola / fallo) es una aproximación: no modela que las moléculas difíciles lo sean para los dos
  envíos a la vez, lo que **reduciría** la ganancia de la divergencia. Tómese el +0,0160 como techo.
- Los 275 del privado son el supuesto de la ronda 19, no un dato oficial. La página de la
  competencia da ~400 moléculas en total pero no publica la partición público/privado.
- La base de 0,505 es una calibración para que los números sean comparables con el leaderboard, no
  una predicción de nuestro puntaje privado.
- No se tocó ningún archivo del repositorio ni ninguna submission.

## Script

`/mnt/project-files/investigacion/finales_eleccion_sim.py`
