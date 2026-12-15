# Ronda 78 — La pareja final si C entra, decidida antes de ver su público

Fecha: 12-dic-2026, 21:35 UTC. Escrito **antes** de que exista el público de C, para que la elección
no se ajuste al número.

Si el público de C sale en 0,532 o por encima, pasamos a tener **tres** candidatas para **dos**
huecos: A (59637501, público 0,532), B (59681180, público 0,529) y C (público por ver). Conviene
tener la regla escrita, porque el puntaje llega esta noche y el cierre es el lunes.

## Lo que sabemos de las tres

| | público | 357 limpias (clase 2) | np250 (clase 1) |
|---|---|---|---|
| A | 0,532 | 0,44106 | 0,93603 |
| B | 0,529 | 0,45660 | 0,94370 |
| C | por ver | **0,49386** | 0,94141 |

C y B son las dos fuertes en clase 2 y están empatadas en clase 1. A es la fuerte en público, que es
la única medición que mezcla las tres clases en la proporción real del test.

## El principio, de la ronda 75

El valor de una pareja no es la suma de sus calidades: es **no tener que apostar a cuál de nuestras
mediciones discrepantes acierta**. Y una cabeza divergente solo paga cuando la segunda acierta y la
primera no. De ahí sale la regla:

**La pareja debe contener la mejor por público y la mejor por panel limpio.** Si las dos coinciden en
el mismo envío, el segundo hueco va al mejor de los restantes por la *otra* medición.

## La tabla de decisión, por el público de C

| público de C | pareja | por qué |
|---|---|---|
| **≥ 0,533** | **C + A** | C pasa a ser la mejor por público *y* por panel. El segundo hueco va a A, que es la que más difiere de C en linaje y la referencia de todo el histórico. B queda fuera porque es, de las dos restantes, la más parecida a C en lo que mide bien. |
| **0,532** | **C + A** | empate en público con A, pero C gana por panel con +0,053 y empata en memorizadas. A sigue como la cobertura del caso "el panel se equivoca". |
| **0,530 a 0,532** | **A + B** | ambigua: no hay evidencia de traslado y C no tiene historial. No cambio dos envíos puntuados por uno sin puntuar. |
| **< 0,530** | **A + B** | la ventaja de panel no se trasladó, que es exactamente el aviso de sghwr en la discusión 767364. C queda fuera. |

**En ningún escenario recomiendo C + B.** Sería quedarse con las dos que miden bien lo mismo
(clase 2 por el panel limpio) y soltar la única que está validada por la medición que mezcla las
clases en la proporción real. Es precisamente la apuesta que la ronda 75 identifica como la única
claramente mala: elegir cuál de las dos mediciones creer en vez de cubrir las dos.

## Lo que falta para afinar esto, y es barato

Para poner números en vez de principios necesito dos conteos sobre la salida por molécula que la PC
ya tiene (`panel607_cartera_notebook.csv` y los replays de A y B):

1. **cabezas divergentes entre C y A**, y entre C y B, con el reparto de aciertos (solo A, solo C,
   ninguna; y lo mismo para B). Es la misma tabla que ya hicimos para A contra B, donde salió 0 a 8 a
   favor de B.
2. **MRR de las tres separado por si la molécula está o no en train**, que es la frontera de la
   clase 1 según la define el anfitrión.

Con el primero, la fórmula de la ronda 74 da el valor de cada pareja en lugar de un argumento: una
cabeza divergente paga `b · (1 − 0,18133)` y nada más. Con el segundo, la inversión de la ronda 76
deja de depender de mis estimaciones de `m1` y `m2`.

Si los conteos no llegan antes de que haya que marcar, la tabla de decisión de arriba se sostiene
sola: está construida sobre el principio de cubrir las dos mediciones, no sobre los números finos.

## Herramienta lista: `valor_pareja_tres.py`

Dejo escrita y probada la herramienta que convierte esos conteos en el valor de cada pareja, para que
cuando lleguen la respuesta sea inmediata. Toma, por cada par de envíos, las cabezas divergentes
contadas en el panel de 607 y el reparto de aciertos, las escala a las 275 privadas y devuelve
E[MRR] de cada uno, de la pareja, y la probabilidad de bronce de los tres.

Probada con los conteos de A y B ya medidos (19 divergentes, 0 para A, 8 para B):

```
A+B: 19 divergentes en 607 -> 9 en 275; a=0,000 (A), b=0,421 (B)
  E[MRR] A 0,42763 | B 0,43907 | pareja 0,43909
  P(bronce) A 0,230 | B 0,394 | pareja 0,394
  pareja sobre el mejor de los dos: -0,000 de bronce
  cota oraculo por molecula: +0,01128 de MRR
```

Lo que confirma, de forma más cruda todavía que la ronda 75: **condicionado a que el panel limpio
tenga razón, el segundo hueco no añade nada** (+0,000 sobre B sola). Todo el valor de marcar dos
está en cubrir la posibilidad de que el panel se equivoque y el público acierte. Por eso la tabla de
decisión se construye sobre cubrir las dos mediciones y no sobre maximizar el valor esperado bajo una
de ellas: bajo una sola medición, la respuesta siempre sería "marca la mejor dos veces", que es
justamente lo que no se puede hacer.
