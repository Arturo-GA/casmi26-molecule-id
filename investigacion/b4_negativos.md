# B4 (negativos en los simuladores): **no se envía.** Los controles la tumban

Medido el 2026-12-13 con `exp102/b4_controles.py` → `exp102/b4_controles.log`.

## Los pesos nunca vieron un espectro negativo

Los tres pesos que usamos son los de MassSpecGym (ver `sello_nist.md`, tres indicios convergentes de
que no hay NIST):

| fichero | sha256 |
|---|---|
| `gen.pt` | `deef0451c1870d2125653bb212c9d95c5b5d9bf80156dfa9b22fedda7db49bea` |
| `inten.pt` | `c49e330e049d3a8b0095026ed694fcf70045c24305354853732aaa5f89d55068` |
| `glacier.pt` | `9192e4c2eeafe83317d5a2c2641e1fc4d68934488757a4faafeb66f2ab397a12` |

**MassSpecGym 1.5 solo trae `[M+H]+` y `[M+Na]+` en la columna de aducto.** No hay un solo espectro
negativo en el entrenamiento, así que puntuar `[M-H]-`, `[M+CHO2]-`, `[M+Cl]-` o `[M+NH4]+` con estos
pesos **es extrapolación pura**, no inferencia. Eso convierte los controles en lo único que decide, y
hacen falta los tres.

## Control 1 — np250: **falla, y no por poco**

De las 46 moléculas con puntaje de negativos, **34 están en np250**.

| población | n | ΔMRR | IC 95 % | cabezas ganadas | **perdidas** |
|---|---|---|---|---|---|
| 12 limpias con puntaje | 12 | +0,04167 | [+0,00000, +0,12500] | 1 | 0 |
| **np250 con puntaje** | **34** | **−0,29804** | **[−0,42966, −0,16176]** | 2 | **17** |
| timsTOF limpias con puntaje | **0** | — | — | — | — |

**Rompe 17 primeros puestos de 34 y gana 2.** El intervalo de confianza está entero por debajo de
cero y a una distancia enorme. La condición era «si np250 pierde alguna cabeza, no se envía»: pierde
17.

## Control 2 — timsTOF: no se puede hacer

**Ninguna de las moléculas con puntaje de negativos es a la vez limpia y timsTOF: n = 0.** El panel no
tiene ese caso, igual que ya pasaba en `g58a_ciegas.md`. El control no sale ni bien ni mal: **no
existe**.

## Control 3 — permutación

Se barajan los puntajes dentro de cada grupo de fórmula, conservando qué candidatas están cubiertas,
400 veces.

| población | ΔMRR real | media barajada | p95 barajado | barajados que igualan o superan al real |
|---|---|---|---|---|
| 12 limpias | +0,04167 | −0,08838 | +0,03181 | **0,040** |
| np250 | −0,29804 | −0,32887 | −0,22941 | **0,330** |

En las 12 limpias hay **algo** de señal: solo el 4 % de los barajados llega al resultado real. Pero
en np250 **el 33 % de los barajados lo iguala o lo supera**, o sea que ahí el puntaje del simulador
**no lleva información**: el daño es el de inyectar ruido en una lista que ya estaba casi perfecta.

Nota de método: el control que se pidió era barajar los **espectros** entre moléculas de m/z parecido
y volver a predecir. Eso exige otra corrida del kernel, porque de la v9 solo tengo los puntajes por
candidata y las candidatas son distintas en cada molécula. El de permutación dentro de la lista
responde a la misma pregunta por otra vía, y hay que leerlo como lo que es: **un control distinto del
pedido**, más débil contra la hipótesis «el modelo acierta por el m/z del precursor y no por el
espectro».

## El balance, y la corrección a lo que yo mismo dije hace una hora

Le dije a Arturo que esta vía daba **+0,0014 y no rompía nada**. **Eso era falso y la causa es mía:**
medí solo el subconjunto limpio y no pasé la fusión por np250, que es donde están 34 de las 46
moléculas afectadas. Con el panel completo:

> (12 × (+0,04167) + 34 × (−0,29804)) / 607 = **−0,0159**

o sea que B4 **perdería** unas tres veces lo que ganó C de margen en el panel. La afirmación correcta
es: **la fusión de negativos suma en las limpias y destruye np250, y el saldo es claramente
negativo.**

## Decisión

**B4 no se envía.** No se crea el dataset privado con las ruedas, no se toca el notebook de A, no se
gasta cupo. Queda cerrada como vía, con el mecanismo entendido: sin negativos en el entrenamiento, el
simulador no puede puntuarlos, y donde la lista base ya es buena (np250, MRR 0,94) solo puede
estropearla.

**Lo que sigue en pie de todo esto:** el hueco es real —29 de 400 moléculas del test son ciegas y el
18 % de sus espectros es modo negativo (ver `g58a_ciegas.md`)—, pero **no se tapa con estos pesos**.
Haría falta un modelo entrenado con espectros negativos. FIORA vuelve a ser candidato por esa razón,
no por la que yo dije antes: no como segunda opinión, sino como el único que podría tener mecanismo.
Su coste sigue sin medir.
