# Cabezas divergentes A / B — quién acierta cuando difieren

**Fecha:** 2026-12-12 · **Medido en CPU** sobre los replays del panel de 607, sin GPU y sin envíos.

- **A** = `exp100/out/w_base/submission.csv` (la pila del 0,532, envío **59637501**).
- **B** = `exp100/out/w_nostrat/submission.csv` (sin STRAT, envío **59681180**), la réplica
  «exacta (`w_nostrat`)» que cita `segundo_final.md`.

Primero una corrección mía: dije antes que el replay de B no existía en esta máquina. **Sí existe.**
Mi búsqueda lo pasó por alto porque corté el listado a 20 líneas y `w_base` ordena primero. El
archivo de 400 filas que sí encontré (`exp101/out_nostrat/submission.csv`) es el **envío de test** de
B, que no tiene verdad conocida y no puede responder quién acierta.

## El resultado

**19 moléculas con puesto 1 distinto** — 14 en las limpias y 5 en np250 — que coincide exactamente
con las «19 cabezas» registradas en `segundo_final.md`.

| Subconjunto | n | acierta solo A | acierta solo B | ninguna |
|---|---:|---:|---:|---:|
| **limpias (357)** | **14** | **0** | **4** | 10 |
| np250 (control de memorización) | 5 | 0 | 4 | 1 |
| **total** | **19** | **0** | **8** | 11 |

Por panel, en las limpias:

| Panel | n | A | B | ninguna |
|---|---:|---:|---:|---:|
| ciead | 7 | 0 | 4 | 3 |
| myco | 5 | 0 | 0 | 5 |
| mycoext | 2 | 0 | 0 | 2 |

## Qué significa

**A no gana ni una sola de las 19.** Donde las dos pilas discrepan en el puesto 1, o acierta B o no
acierta ninguna: **8 victorias de B contra 0 de A**, sin una sola derrota. En el subconjunto limpio,
que es el que importa, son **4 a 0**.

Tres matices que hay que decir, porque la tabla sola exagera:

1. **La mitad de las victorias de B son np250**, donde 248 de 250 están memorizadas en el train
   oficial. Descontadas esas, la ventaja real es **4 a 0 sobre 14**, no 8 a 0 sobre 19.
2. **10 de las 14 divergencias limpias no las acierta ninguna.** La discrepancia señala listas
   difíciles más que una pila mejor: en myco y mycoext (7 casos) ninguna de las dos acierta nunca.
3. **Las 4 victorias limpias están todas en ciead.** Ningún panel aporta una victoria a A, pero
   tampoco la ventaja de B aparece fuera de un solo panel.

## Por qué B sigue siendo la recomendación para el segundo final

Con el criterio de «más victorias que derrotas en el puesto 1 y ΔMRR no negativo», B **pasa sin
discusión**: 4-0 en limpio, y la medida global del panel limpio ya le daba +0,0155 [+0,0088,
+0,0227]. No es una mejora grande, pero es consistente y no se paga con ninguna cabeza perdida.

Dato aparte que ayuda a entender el mecanismo: comparando el replay de A con el guardado justo antes
de la etapa que configura STRAT, **351 de 607 listas cambian de orden pero ni una cambia de puesto 1**.
Esa etapa reordena por debajo del primero; las 19 cabezas divergentes vienen de lo que STRAT arrastra
después, no de que mueva cabezas por sí misma.

## Reproducir

```
exp102/ab_cabezas.py     # tabla y detalle
exp102/ab_cabezas.csv    # una fila por molécula: panel, grupo, A_ok, B_ok, SMILES de cada cabeza
```
