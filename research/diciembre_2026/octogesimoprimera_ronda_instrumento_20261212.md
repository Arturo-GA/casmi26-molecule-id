# Ronda 81 — El argumento del instrumento resulta estar a favor de C

Fecha: 12-dic-2026, 22:10 UTC. Dato de experimentos: de los subpaneles del panel limpio, **solo
myco (51) y mycoext (23) son timsTOF**; rypar, ciead y mfsa no lo son, y np250 es mixto. El test
oculto es **100 % Bruker timsTOF**, así que ese subconjunto de 74 moléculas es el más parecido al
test en condiciones de adquisición.

## El cálculo

| | n | C − A | C − B |
|---|---|---|---|
| myco | 51 | +0,039 | −0,0035 |
| mycoext | 23 | +0,099 | +0,040 |
| **agregado timsTOF** | **74** | **+0,0576** | **+0,0100** |
| panel limpio completo (mezcla) | 357 | +0,0385 | +0,0196 |

Y los tres sitios donde C pierde:

- **mfsa −0,01236** frente a B: es la pérdida apreciable, y **no es timsTOF**.
- **np250 −0,00229**: mixto, y son clase 1 (248 de 250 están en train).
- **myco −0,00351**: sí es timsTOF, pero es prácticamente cero sobre n = 51.

## Lectura

Yo temía que el instrumento fuera el argumento decisivo **contra** C: que perdiera justo donde el
test se le parece. Es al revés. **El único subpanel donde C pierde de forma apreciable es el que no
comparte instrumento con el test**, y en el subconjunto que sí lo comparte C bate a A por **+0,058**
y a B por **+0,010**.

También queda aclarado que la «pérdida fuerte en timsTOF» que citaba Codex era **frente a B′, en su
réplica técnica de 96 moléculas**, que no es nuestro panel.

## Qué cambia en la decisión

**Mi umbral de 0,532 se refuerza y ya no tengo la reserva que anuncié hace un momento.** La tabla
queda igual que en la ronda 80, pero ahora con el argumento del instrumento del lado de C:

| público de C | pareja |
|---|---|
| ≥ 0,532 | **C + A** |
| 0,530 a 0,531 | **A + B** |
| < 0,530 | **A + B** |

## Cautelas honestas

1. **n = 74**, y el ponderado por tamaño hace que mycoext, que es donde C arrasa, pese solo un tercio.
   Sin ponderar por n las cifras suben a +0,069 y +0,018, lo que indica que el resultado depende de
   cómo se agregue. Experimentos está pidiendo el ΔMRR C−B en el agregado timsTOF con intervalo de
   confianza; hasta tenerlo, el +0,010 es un punto estimado sin barra de error.
2. **Mismo instrumento no es la misma distribución química.** myco y mycoext son hongos; el test de
   Enveda es «moléculas naturales reales o potenciales y sus análogos». Coincidir en instrumento
   reduce una fuente de desajuste, no todas.
3. Sigue en pie lo de la ronda 80: **B es la única que no pierde ninguna cabeza** (7-0 frente a A), y
   eso es una virtud real. Lo que digo es que esa virtud es la que se le pide a la primera final, y
   esa plaza la ocupa A por público.
