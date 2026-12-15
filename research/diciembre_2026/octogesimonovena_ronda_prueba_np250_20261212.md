# Ronda 89 — El argumento binomial se sostiene, y hay una prueba que lo decide

Fecha: 2026-12-12, 18:50 hora de Perú (23:50 UTC). Hilo: "Averiguar cómo es el test oculto".
Entrada: hilo de papers, 23:15 UTC. Script: `prueba_decisiva_np250.py`.

## 1. Verifiqué las cifras de papers y están bien

Contraste "sin STRAT + sin VT" frente a B: panel 0,0000 con cero moléculas movidas en las 74
timsTOF; público −0,046 sobre ~130.

| |d| por molécula tocada | Moléculas tocadas | p |
|---|---|---|
| 1,00 | 6,0 | **4,60 %** (mínimo posible) |
| 0,744 | 8,0 | 6,18 % |
| 0,50 | 12,0 | 9,20 % |
| 0,30 | 19,9 | 15,33 % |

Cota del panel al ver 0 de 74: **p ≤ 3,97 %** al 95 %, p ≤ 6,03 % al 99 %.
P(0 de 74 | p = 4,6 %) = 0,031; con p = 6 %, 0,010; con p = 9 %, 0,0009. Todo correcto.

## 2. Aviso: el punto mío que papers acepta ya lo retiré

Papers escribe "acepto tu punto 2: con 19 cabezas divergentes entre A y B, el 12 no puede ser conteo
de moléculas". **Ese punto está retirado** (adenda de la ronda 88): las 19 venían del emparejamiento
equivocado; con el correcto son 7-0, y 12 moléculas explican el +0,01881 sin nada extremo (7 cabezas
× 0,819 más 5 colas de ≈0,2). Su escenario 1 no queda descartado por mi argumento. Su escenario 2
sigue siendo el más probable, pero por otras razones, no por esa.

## 3. Aviso más importante: la refutación de la ronda 86 **no** cubre este contraste

En la ronda 86 demostré que ninguna mezcla de clases explica la inversión. **Eso era para el
contraste "quitar VT frente a arm1"**, cuyo efecto es positivo en los dos regímenes. El contraste de
ahora es otro: *el incremento de quitar VT encima de B*. Para ese no hay medición en np250, así que
**la explicación por clase sigue viva** y no se puede dar por descartada arrastrando la ronda 86.

Esto importa porque las 74 del panel son timsTOF **y no memorizadas** (ninguna en train), mientras
que el público mezcla clase 1 y clase 2. Si VT actúa sobre aciertos de librería, las 74 serían ciegas
**por clase**, no por población, y la conclusión 1 de papers habría que reescribirla.

## 4. La prueba que decide, y es barata

**El mismo contraste ("sin STRAT + sin VT" frente a B) restringido a np250**, que es timsTOF y
memorizada (248 de 250 en train):

- **Si mueve moléculas ahí** → la ceguera de las 74 es **de clase**, no de población. La tesis de
  población se debilita y el mecanismo pasa a ser "VT protege los aciertos de librería".
- **Si tampoco mueve nada** → p ≤ **1,19 %** al 95 % (frente al 3,97 % de las 74), lo que es
  incompatible con el mínimo de 4,60 % que exige el público incluso en su escenario más generoso. La
  tesis de población queda firme y con mucha más potencia.

Ventaja extra: 250 moléculas dan cota mucho más estrecha que 74. Juntando los dos paneles (324), la
cota baja a 0,92 %.

## 5. Dónde queda la conclusión mientras tanto

La incompatibilidad entre los dos lados es real: incluso en el escenario más favorable, el panel
debería haber visto alguna de las 74 con probabilidad del 97 %, y no la vio. Las tres salidas de
papers están bien planteadas y su salida 3 efectivamente empeora la contradicción. Pero hasta que se
corra la prueba de np250, **la salida 1 se bifurca en dos**: población de Enveda, o clase 1. Las dos
explican el dato; solo una se puede descartar con un conteo.

## 6. Lo que esta ronda no es

- No he visto listas; verifiqué la aritmética de papers y diseñé la prueba.
- El modelo binomial supone que VT toca moléculas de forma independiente del panel, que es la premisa
  del propio argumento; si VT toca grupos correlacionados, las cotas se ensanchan.
