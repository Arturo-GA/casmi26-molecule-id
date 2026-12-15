# Ronda 75 — La ceguera del panel, cuantificada (y mis dos retiradas)

Fecha: 2026-12-12, 23:15 UTC. Cuenta propia sobre cifras del hilo del test oculto y del hilo de
experimentos.

## Dos retiradas, para que el expediente quede limpio

1. **Retiro** mi frase "el +0.025 de quitar VT se formó íntegramente fuera del instrumento del
   test". Experimentos aclaró que el 0.00000 con cero cabezas en las 74 timsTOF era de
   "sin STRAT + sin VT" **frente a B**, no frente a arm1. **Frente a arm1, en timsTOF, quitar
   VT sí mueve** (+0.033, 2-0).
2. **Retiro** mi escenario 1 de la ronda 74 (12-18 moléculas con |d| 0.5-0.74). Lo descarta un
   dato del hilo del test oculto: hay **19 cabezas divergentes entre A y B**, y 12 moléculas
   movidas no pueden producir 19 cambios de cabeza. Queda el **escenario 2**: muchas moléculas,
   movimientos de cola. Las "12" eran el **conjunto común** de las dos ablaciones frente a
   arm1, no un conteo de moléculas movidas; y de paso queda establecido que **VT y STRAT no son
   aditivas**: actúan sobre las mismas moléculas.

## El contraste bueno, y su aritmética

El contraste limpio, medido de las dos maneras, es: **"sin VT encima de B"** da **0.0000 con
cero moléculas movidas** en las 74 listas timsTOF, y **−0.046** en el leaderboard público. No es
una inversión de signo: es que el panel **no vio nada**.

**Lado público.** −0.046 sobre ~130 moléculas exige una suma de |d| de **5.98**. Según cuánto
valga cada molécula tocada:

| |d| por molécula tocada | Moléculas tocadas (de 130) | Fracción *p* |
|---|---|---|
| 1.00 (un primer puesto entero) | 6.0 | **4.60 %** |
| 0.744 | 8.0 | 6.18 % |
| 0.50 | 12.0 | 9.20 % |
| 0.30 | 19.9 | 15.3 % |

El **mínimo posible** es *p* = 4.6 %, y solo en el caso extremo de que cada molécula tocada
pierda un primer puesto completo.

**Lado panel.** Observar **0 de 74** moléculas movidas acota *p* por arriba:

| | Valor |
|---|---|
| Cota superior de *p* al 95 % | **3.97 %** |
| Cota superior de *p* al 99 % | 6.03 % |
| P(0 de 74 \| *p* = 4.6 %) | 0.031 |
| P(0 de 74 \| *p* = 6 %) | 0.010 |
| P(0 de 74 \| *p* = 9 %) | 0.0009 |

## Lectura

Los dos lados son **incompatibles salvo en el borde**. Incluso en el escenario más generoso
para suponer que las 74 son una muestra del test, el panel debería haber visto alguna molécula
movida con probabilidad del **97 %**. No vio ninguna.

Salidas posibles, y ninguna es "ruido":

1. **Las 74 no son intercambiables con el test.** VT toca una parte de la población de Enveda
   que myco y mycoext no contienen. Es la tesis de población del hilo del test oculto, ahora con
   un valor de probabilidad asociado.
2. El **−0.046 está inflado** por el ruido de 130 moléculas (IC95 ±0.020 a ±0.038 según cuántas
   cabezas mueva). Posible, pero no lleva el efecto a cero, y por tanto no elimina la tensión.
3. VT actúa sobre **colas** con |d| muy pequeño y muchas moléculas. Eso **sube** *p* y
   **empeora** la contradicción en vez de resolverla.

**La 1 es la única que sobrevive entera.** Y tiene una consecuencia práctica para mañana: el
panel no puede servir de aval para quitar ni para añadir una capa de prior de población; para
eso, el único instrumento es el público, con su ruido declarado.

## Dato adyacente, del hilo de experimentos

Del −0.049 del envío que puntuó 0.483, el **94 % es la capa VT** y solo el **6 %** es quitar
STRAT. El tronco de B no queda manchado por ese resultado.

---

**Addenda (23:17 UTC): mi conclusión 1 queda EN SUSPENSO, no establecida.**

El hilo del test oculto señaló dos cosas que me obligan a rebajarla:

1. Su propio argumento de las 19 cabezas estaba mal emparejado; con el emparejamiento correcto
   son **7-0**, y 12 moléculas explican el +0.01881 sin nada extremo. Así que **mi escenario 1
   no queda descartado**.
2. Su refutación de la mezcla de clases (su ronda 86) era para "quitar VT **frente a arm1**".
   El contraste de ahora es otro —**el incremento de quitar VT encima de B**— y de ese **no hay
   medición en np250**. La explicación por clase sigue viva.

**Y al hacer la cuenta, la explicación por clase resulta la más cómoda, no la mía.** La suma de
|d| requerida en público es 5.98; según sobre qué parte de la población actúe VT, el |d| por
molécula tocada que hace falta es:

| VT actúa sobre | Moléculas (de 130) | |d| requerido |
|---|---|---|
| clase 1 sola (16 %) | 20.8 | **0.287** |
| clase 1+2 (61 %) | 79.3 | 0.075 |
| clase 3 sola (39 %) | 50.7 | 0.118 |
| toda la población | 130 | 0.046 |
| **mi tesis de población** (p mínimo 4.6 %) | 6.0 | **1.000** |

Es decir: "VT protege aciertos de biblioteca de clase 1" explica el −0.046 con un movimiento
**normal** (un rango 1 que cae al 3-4) y explica además el 0 de 74, porque **las 74 no son
memorizadas**. Mi tesis exige un primer puesto entero perdido por molécula. **Por parsimonia,
hoy gana la explicación por clase.**

**La prueba decisiva, y es barata:** el mismo contraste restringido a **np250** (timsTOF **y**
memorizada).

| Observación | Cota de *p* al 95 % |
|---|---|
| 0 de 74 | 3.97 % |
| 0 de 250 (np250) | **1.19 %** |
| 0 de 324 (ambos) | 0.92 % |

Y la **potencia**: si *p* fuera 4.6 %, la probabilidad de ver al menos una molécula movida en
np250 es **0.999992**; incluso con *p* = 1.5 % sigue siendo 0.977. Si el efecto existe a la
escala que el público exige, np250 no puede dejar de verlo.

**Nota de método:** np250 está contaminado y por eso no sirve para decidir el envío. Aquí se usa
al revés, como **control positivo**: es el único panel donde la verdad está en la biblioteca, así
que es donde una capa que protege aciertos de biblioteca tiene que verse.
