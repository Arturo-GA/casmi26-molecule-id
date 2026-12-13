# Barrido de `penalty` (búsqueda inversa) en el canal de biblioteca: **no concluye, y digo por qué**

Medido el 2026-12-13 con `exp102/penalty_lib.py` → `exp102/penalty_lib.log`. 2000 repeticiones de
bootstrap, semilla 20261213, tolerancia 0,01 Da, mínimo 4 picos emparejados.

La hipótesis venía de `picos_densidad.md`: nuestras consultas traen 230 picos de mediana y las
bibliotecas no Enveda unos 20, así que una similitud simétrica castiga los ~210 picos de la consulta
sin pareja, que solo reflejan que la referencia se midió con menos sensibilidad. La corrección es un
parámetro:

```
sum_qry = sum_matched_qry + (sum_total_qry - sum_matched_qry) * (1 - penalty)
```

## Lo primero: el control que se pidió no se puede hacer, y eso condiciona todo

Se pidió que `penalty = 0` reprodujera A exactamente. **No puede, y no por un fallo: por donde vive
el código.** En el notebook de A la similitud de biblioteca se calcula **aguas arriba**, dentro del
módulo empaquetado; lo único que llega al cuaderno es `library_max`, **un escalar por candidata**. No
se conservan los picos emparejados, ni la referencia que ganó, ni la biblioteca de la que venía. No
hay nada que parchear localmente.

Así que reimplementé el canal desde los espectros. El control que **sí** se puede hacer es comparar mi
similitud con la de A donde las dos existen:

> n = 1306 · mi media **0,5068** · `library_max` de A **0,6925** · correlación **r = 0,6155**

**No es el mismo canal.** Con r = 0,62 y 0,19 de diferencia en la media, lo que mido abajo es *una*
similitud de biblioteca, no *la* de A.

## Cobertura, que es lo que manda

| | |
|---|---|
| moléculas | 607 |
| claves de candidata distintas | 14 529 |
| filas de train leídas | 2 538 424 |
| claves **con** referencia no Enveda | **1208** |
| espectros de referencia encontrados | 107 602 |
| pares (molécula, candidata) con referencia | **1309 de 15 175 (8,6 %)** |
| listas limpias reordenables | **194 de 357** |

**Solo el 8,6 % de las candidatas tiene alguna referencia no Enveda.** Ése es el hecho dominante del
experimento.

## El barrido

| población | penalty | MRR | Δ vs A | IC 95 % | cabezas | gana | pierde |
|---|---|---|---|---|---|---|---|
| **357 limpias** | A | 0,45540 | — | — | — | — | — |
| | 0,0 | 0,34520 | −0,11020 | [−0,13168, −0,08901] | 137 | **0** | 55 |
| | 0,3 | 0,34520 | −0,11020 | [−0,13127, −0,08991] | 136 | **0** | 55 |
| | 0,6 | 0,34520 | −0,11020 | [−0,13241, −0,08972] | 137 | **0** | 55 |
| | 1,0 | 0,34520 | −0,11020 | [−0,13241, −0,08874] | 148 | **0** | 55 |
| **74 timsTOF** | A | 0,37991 | — | — | — | — | — |
| | 0,0 | 0,30849 | −0,07142 | [−0,11336, −0,03418] | 27 | 0 | 7 |
| | 1,0 | 0,30849 | −0,07142 | [−0,11393, −0,03435] | 28 | 0 | 7 |
| **np250** | A | 0,94003 | — | — | — | — | — |
| | 0,0 | 0,93437 | −0,00566 | [−0,02807, +0,01670] | 29 | 11 | 15 |
| | 0,3 | 0,93724 | −0,00279 | [−0,02373, +0,01840] | 28 | 11 | 14 |
| | 0,6 | 0,93790 | −0,00212 | [−0,02386, +0,01860] | 31 | 12 | 15 |
| | **1,0** | 0,92643 | **−0,01360** | [−0,03771, +0,01049] | 36 | 11 | 18 |

## Qué dice y qué no dice

**Lo que NO dice: que la corrección de densidad no sirva.** El −0,110 de las limpias **no mide el
`penalty`**: mide lo que pasa cuando se reordena una lista entera por mi similitud de biblioteca,
mandando al fondo el 91 % de las candidatas que no tienen referencia. Eso destruye el orden de A por
construcción, con cualquier `penalty`. Era un diseño pobre por mi parte.

**Lo que sí dice, y es el dato limpio del experimento:** en las 357 limpias y en las 74 timsTOF el
Δ es **idéntico hasta el quinto decimal en los cuatro valores de `penalty`**. El parámetro cambia los
puntajes —en np250 se ve—, pero **no cambia el orden dentro de las listas limpias**. Donde hay
referencia, suele haber una sola candidata con referencia, así que el orden no depende de la forma de
la similitud sino de **quién tiene referencia y quién no**.

**Y un indicio contra llevarlo al extremo:** np250 es la única población donde el parámetro mueve el
resultado, y ahí **`penalty = 1,0` es claramente el peor** (−0,0136 frente a −0,0021 de 0,6). Ignorar
del todo los picos de la consulta sin pareja hace daño. Si hubiera un óptimo, estaría en la zona de
0,3–0,6, no en 1. Pero los tres intervalos de np250 cruzan el cero, así que es un indicio y no un
resultado.

## Decisión

**Línea cerrada aquí, no refutada.** Para medirla de verdad habría que cambiar el `penalty` **dentro**
del canal de biblioteca real y volver a correr el pipeline, o sea una corrida de Kaggle. Con cuatro
cupos y el panel habiéndonos engañado dos veces hoy en el signo, **no la recomiendo**: el diagnóstico
de densidad es sólido (`picos_densidad.md`) pero su corrección no se puede validar sin gastar un
envío a ciegas.

Lo que queda anotado para quien retome: la cobertura del canal no Enveda es del 8,6 %, así que el
techo de cualquier arreglo en ese canal es pequeño por construcción, **sea cual sea la similitud**.
