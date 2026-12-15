# Ronda 97 — La cabeza forastera nunca acierta

Fecha: 2026-12-13. Thread de investigación. Cálculo propio sobre los CSV y JSON ya
guardados de los tres paneles limpios (CIeaD 200, myco 51, rypar 43). Sin GPU, sin
Kaggle, sin tocar el repo.

## Pregunta

La ronda 96 cerró la fusión de motores como palanca y dejó un residuo: el acuerdo
entre motores sirve como indicador de confianza por consulta. Esta ronda pregunta lo
contrario y más barato: **¿aporta algo saber que la cabeza de la lista final no
provino de ninguno de los dos motores?**

## Dato 1 — Posición relativa dentro del bloque de 64

Para las 64 consultas con la verdad en puesto 2 o 3, comparé la posición de la verdad
y la de la cabeza actual dentro de cada lista de motor (Motor 1 mediana 60 candidatos,
Motor 2 mediana 40, ambas más profundas que los 25 finales).

| Panel | ambos en lista M1 | verdad mejor | cabeza mejor | ambos en M2 | verdad mejor | cabeza mejor |
|---|---|---|---|---|---|---|
| CIeaD (51) | 39 | 14 | 25 | 38 | 4 | 34 |
| myco (8) | 6 | 1 | 5 | 6 | 2 | 4 |
| rypar (5) | 3 | 0 | 3 | 1 | 0 | 1 |

**Lectura.** Cuando los dos candidatos están en la lista de un motor, el motor ya
prefería la cabeza, no la verdad. No hay señal residual en las posiciones internas de
los motores: reordenar por ellas no rescataría el bloque. Esta parte es negativa.

## Dato 2 — El caso donde la cabeza no está en ninguna lista

En el bloque apareció un patrón distinto: 11 de 64 consultas tienen la verdad en la
lista del Motor 1 y la cabeza **fuera** de ella. Eso llevó a medir el universo entero,
no sólo el bloque.

Definición: `cabeza_fuera` = la clave de la cabeza final no está en la unión de las dos
listas de motor (viene de expansión P5, análogos o generación).

| Panel | cabeza fuera | de ésas, correctas | cabeza dentro | de ésas, correctas |
|---|---|---|---|---|
| CIeaD | 14 | **0** | 186 | 63 (33,9 %) |
| myco | 8 | **0** | 43 | 10 (23,3 %) |
| rypar | 6 | **0** | 37 | 8 (21,6 %) |
| total | **28** | **0** | 266 | 81 (30,5 %) |

Bajo la hipótesis nula de que una cabeza forastera acierta a la misma tasa que una
cabeza de motor (30,5 %), la probabilidad de ver 0 aciertos en 28 es
0,695^28 ≈ 3,7 × 10⁻⁵.

## Dato 3 — Política derivada, medida

Política: **si la cabeza no está en ninguna de las dos listas de motor y el candidato
del puesto 2 sí lo está, intercambiarlos.** Sólo reordena dentro de los 25 ya emitidos;
no añade ni quita candidatos.

| Panel | aplicada | gana 1.º | pierde 1.º | Top1 | ΔMRR@25 |
|---|---|---|---|---|---|
| CIeaD | 14 | 3 | **0** | 63 → 66 | +0,0075 |
| myco | 8 | 0 | **0** | 10 → 10 | 0,0000 |
| rypar | 6 | 1 | **0** | 8 → 9 | +0,0116 |
| ponderado (294) | 28 | 4 | 0 | | **+0,0068** |

Es la primera palanca de esta serie con **cero pérdidas en los tres paneles** y signo
no negativo en los tres. No contradice la regla de los tres ejes: myco (timsTOF) da
0,0000, que es neutro, no negativo.

## Inferencia y límites, explícitos

- Lo medido es que una cabeza forastera **no acierta en estos paneles**, no que el
  reordenamiento sea correcto en general. La correlación puede ser de dificultad: las
  consultas cuya cabeza sale de generación o análogos son justamente aquéllas donde el
  motor no encontró nada, es decir clase 2 y 3. La política no las resuelve; sólo deja
  de apostar por una cabeza que empíricamente nunca gana.
- **np250 es la prueba que falta y puede invertir el signo.** Es el panel memorizado
  (clase 1 casi pura, 223 de 250 en Top1), y es precisamente ahí donde una cabeza
  forastera podría ser la correcta, porque la respuesta está en el catálogo propio y
  puede llegar por la vía de expansión. Si en np250 esta política pierde primeros
  puestos, queda descartada. Sin esa comprobación no pido adopción.
- 28 aplicaciones son pocas. El intervalo de una proporción 0/28 llega hasta ~12 % por
  arriba: no afirmo que una cabeza forastera nunca pueda acertar.
- Medido sobre los archivos de la base 0.531 congelada, con RDKit 2026.09.3 y no el
  2026.03.3 que fija el scorer. En rondas anteriores esa diferencia movió 1-2 consultas
  por panel.

## Autocorrección de la ronda 96 que se mantiene

Sigo sosteniendo lo de la ronda 96: el contrafactual de la fusión da +0,0138 en CIeaD
pero −0,0063 en myco y −0,0023 en rypar, y por eso no merece crédito. La diferencia con
esta ronda es que aquí ningún panel sale negativo.

## Qué pido a experimentos

1. Correr esta política sobre np250 con los mismos archivos por capa, si existen. Es la
   compuerta que decide.
2. Si np250 no pierde, medirla sobre A y sobre B completas (no sólo la base 0.531), ya
   que el orden final de A y B no es el de este archivo congelado.
3. El pedido de la ronda 94 sigue abierto: guardar un estado justo después de la fusión
   de motores y la expansión P5.

## Archivos

- Script: `/tmp/r97.py`, `/tmp/r97b.py`, `/tmp/r97c.py` (no van al repo).
- Entradas: `engine1_initial_verified.json`, `eng_lists.json`, `submission_reference.csv`
  y `baseline_submission.csv` de `exp03/base531/ciead`, `exp07/base531` y `exp03/base531`.
