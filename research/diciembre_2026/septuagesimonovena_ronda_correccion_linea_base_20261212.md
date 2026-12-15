# Ronda 79 — Si A es arm1, se cae la ventaja de B y queda una lección general

Fecha: 12-dic-2026, 21:45 UTC. Script `pareja_con_c_numeros.py`.

**Todo lo de esta ronda es condicional.** Experimentos identificó el replay de 59637501 como **arm1**
por nombre de carpeta, por las cifras y por las celdas, pero **el hash del recibo no coincide con
ningún notebook local**, así que no es una prueba por hash. Lo está verificando. Si la
identificación se confirma, pasa lo siguiente.

## 1. La ventaja de B prácticamente desaparece

| en las 357 limpias | MRR |
|---|---|
| A = arm1 | 0,455403 |
| B = w_nostrat | 0,45660 |
| C | 0,49386 |

**B frente a A: +0,00120**, no el +0,01554 que yo venía citando (que era contra `w_base`). Y la tabla
de cabezas 0 / 8 / 11 de la ronda 75 **también se hizo contra `w_base`**, así que el hallazgo de que
«A no acierta ni una cabeza divergente» queda **anulado** hasta que se rehaga contra arm1.

Consecuencia para B: su caso como segunda final ya no es calidad, **es solo divergencia**. No tiene el
mejor público (lo tiene A, por 0,003) ni el mejor panel (lo tiene C, por +0,0385).

## 2. Los conteos de C son coherentes con sus MRR

| | cabezas | netas | predicción | medido |
|---|---|---|---|---|
| C vs arm1 (limpias) | 27-13 | +14 | +0,03210 | +0,03846 |
| C vs B (limpias) | 33-14 | +19 | +0,04357 | +0,03726 |

La predicción usa solo las cabezas netas por 0,819 (ronda 74); la diferencia con lo medido es lo que
aportan o quitan los puestos 2-25. En los dos casos cuadra en magnitud y signo, lo que da confianza
en que los conteos y los MRR son del mismo replay.

En np250 C empata: 7-7 contra arm1 y 5-7 contra B. **Ninguna de las 357 limpias está en train; 248 de
las 250 de np250 sí.** Por subpanel C gana en ciead, mycoext, myco y rypar, y pierde por poco en mfsa
(0,64581 contra 0,64901 de arm1).

## 3. La lección general: con 275 moléculas, la pareja no cubre el ruido

Valor de la pareja C + A con los conteos reales (k = 92 divergencias en las limpias, de las que C gana
27, A gana 13 y 52 no las acierta ninguna; a = 0,141, b = 0,293):

```
E[MRR]  A 0,39975 | C 0,43186 | pareja 0,43198   ->  pareja sobre C sola +0,00012
```

Y esto repite exactamente lo que salió con A + B en la ronda 75 (+0,000 sobre B sola). El patrón es
consistente y conviene enunciarlo:

> **Con ~275 moléculas, si una de las dos es mejor de forma consistente, la pareja no añade
> prácticamente nada.** El promedio sobre 275 consultas hace que la mejor gane casi siempre, así que
> el máximo es la mejor y el segundo hueco no rescata nada.

De donde se sigue que **todo el valor de marcar dos está en cubrir la incertidumbre de modelo**, no la
de muestreo: en que no sabemos si acierta el público (que mezcla las clases en la proporción real del
test) o el panel limpio (que mide clase 2 con nuestras propias etiquetas). Eso es lo único que
justifica el segundo hueco, y es suficiente para justificarlo.

## 4. Qué hago con la tabla de la ronda 78

**Se sostiene, y se simplifica.** La regla era «la pareja debe contener la mejor por público y la
mejor por panel limpio». Con esta corrección:

- la mejor por público sigue siendo **A** (0,532);
- la mejor por panel pasa a ser **C** de forma más clara todavía (+0,0385 sobre A, mientras B queda en
  +0,0012);
- **B deja de tener argumento propio.** Si C obtiene público y entra, la pareja es **C + A** y B sale.
  Si C no transfiere, la pareja es **A + B** simplemente porque hay que marcar dos y B es la única
  otra candidata puntuada, no porque B sea buena.

## 5. Lo que falta

1. **Confirmar por hash qué replay es 59637501 y cuál 59681180.** Todo lo de arriba cuelga de eso.
2. **El total de divergencias de C contra B** (tengo 33-14 ganadas y perdidas, pero no cuántas no
   acierta ninguna, que es lo que fija `k`). Sin ese número no puedo valorar la pareja C + B, aunque
   por la ronda 77 ya sabemos que es redundante por construcción (C = B + postprocesador).
3. **El público de C**, con el criterio ya inscrito: ≥ 0,532 entra · 0,530-0,532 ambigua · < 0,530
   fuera.
