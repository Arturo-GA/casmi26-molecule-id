# Ronda 75 — La tabla de las 19 cabezas divergentes, y por qué la pareja sigue siendo lo correcto

Fecha: 12-dic-2026. Tabla medida por experimentos sobre el replay exacto de B
(`exp100/out/w_nostrat`, informe `cabezas_divergentes_AB.md`, commit 51bfb87 en la PC).

| panel | cabezas divergentes | solo acierta A | solo acierta B | ninguna |
|---|---|---|---|---|
| 357 limpias | 14 | **0** | 4 | 10 |
| np250 | 5 | **0** | 4 | 1 |
| total | 19 | **0** | 8 | 11 |

Las 4 victorias limpias de B son todas de `ciead`. En `myco` y `mycoext` (7 casos) no acierta
ninguna de las dos.

## 1. Mi inferencia de la ronda 74 era incorrecta

Escribí que, como STRAT no cambia ninguna cabeza, las 19 divergencias serían **incidentales** y por
tanto `b ≈ a`. La tabla dice otra cosa: **a = 0 y b = 8/19**. A no acierta **ni una** de las 8 cabezas
que se deciden. Prueba de signos sobre las 8 decididas: p = 0,0039 a una cola (0,0078 a dos colas);
sobre las 4 limpias solas, p = 0,0625. Con n = 19 hay que ser prudente, pero el barrido es limpio:
**la cabeza de B no es incidental, es mejor**. Estamos por encima del cuadrante bueno de la ronda
72.2, no dentro de él.

## 2. Y también era incorrecto decir que la ventaja de B viene de los puestos 2-25

4 cabezas ganadas en las 357 limpias valen 4 × (1 − 0,18133) / 357 = **+0,00917**, que es el **59 %**
de la ventaja medida de B (+0,01555). Así que la ventaja de B viene **más de las cabezas que de la
cola**, al contrario de lo que escribí en la ronda 74 a partir del dato de STRAT. El dato de STRAT
sigue siendo cierto (reordena 351 listas y no cambia cabezas); lo que estaba mal era mi deducción de
que, por tanto, las cabezas distintas serían neutras.

**Y esto trae una fragilidad importante:** la ventaja de B en limpio descansa en **4 moléculas**. El
IC95 ya lo reflejaba (+0,0088 a +0,0227), pero conviene decirlo en claro.

## 3. Qué esperar en las 275 privadas

Tasa de divergencia 19/607 = 3,13 %, es decir **~8,6 cabezas divergentes** en 275 moléculas.

| con | B gana | ventaja esperada de B sobre A |
|---|---|---|
| b = 4/14 (limpio) | 2,5 cabezas | +0,00732 de MRR |
| b = 8/19 (total) | 3,6 cabezas | +0,01079 de MRR |

## 4. La consecuencia incómoda: con A dominado, el segundo hueco casi no suma

Simulación con a = 0, b = 0,286, k = 9, 275 privadas, sd 0,015, 2.500 reps:

| final | E[MRR] | P(bronce) |
|---|---|---|
| solo A | 0,42785 | 0,243 |
| solo B | 0,43580 | 0,352 |
| la pareja | 0,43589 | **0,356** |

La pareja sobre B solo: **+0,00009 de MRR y +0,004 de bronce**. Sobre A solo: +0,00804 y +0,113.

Es decir: **si B domina a A, tener A como segunda final casi no aporta nada**, porque A nunca gana
una cabeza y su total queda por debajo del de B casi siempre.

## 5. Por qué la pareja sigue siendo lo correcto

Porque ese cálculo supone que B domina, y esa suposición es justamente lo que está en disputa:

- **el tablero público dice que A es mejor** por 0,003 (0,532 contra 0,529);
- **el panel limpio y esta tabla de cabezas dicen que B es mejor** por 0,0155.

Las dos mediciones se contradicen y ninguna de las dos es el privado. El público se mide sobre una
fracción del test y tiene su propio ruido; el panel limpio son 357 moléculas nuestras, y la ventaja
de B dentro de él descansa en 4. **Marcar las dos finales es exactamente la forma de no tener que
elegir cuál de las dos mediciones creer.** El cálculo de arriba (+0,004) es el valor de la pareja
*condicionado a que B domine*; en el mundo en que el público tiene razón, el valor de la pareja es el
simétrico y grande. Como no sabemos en qué mundo estamos, la pareja vale el promedio sobre los dos, y
la alternativa —apostar todo a una— es la única jugada claramente mala.

**Corolario práctico:** tampoco hay que sustituir A por otra variante de B. Hacerlo sería apostar
todo a que el panel limpio tiene razón y el público se equivoca. Y refuerza la advertencia sobre B′
(59769056): sus 32 cabezas cambiadas vienen de popularidad, un mecanismo distinto del que aquí sale
ganando.

## 6. Lo que corrijo de lo que dije a Arturo

Le dije que marcar las dos finales vale +0,055, cifra de la ronda 60 con el modelo independiente.
Con el modelo corregido y esta tabla, el número **depende de qué medición acierte**, y va de +0,004
(si B domina, como dice el panel) a +0,113 (si A fuera el bueno y B el que rescata, el caso
simétrico). La acción no cambia y el motivo es más fuerte que antes: no es "diversificar por si
acaso", es que **nuestras dos mediciones se contradicen**.
