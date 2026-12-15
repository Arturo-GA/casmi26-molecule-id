# Ronda 53 — la aritmética de la medalla: la plata está a UNA molécula, y la higiene no llega

Fecha: 2026-12-12. Autor: hilo "Averiguar cómo es el test oculto".
Script: `puestos_muertos_valor.py`.

## El dato que cambia la prioridad

Tablero de hoy: nosotros 0,532 (puesto 637 de 7.299), bronce 0,532, **plata 0,533**, oro 0,561.
La medalla se decide en el privado, que con el reparto habitual son ~275 moléculas de las ~400.

Peso de una sola molécula privada: **1/275 = 0,00364**.

| movimiento de una sola molécula | ΔMRR privado |
|---|---|
| entrar en el puesto 1 estando ausente | **+0,00364** |
| subir del puesto 2 al 1 | **+0,00182** |
| subir del 3 al 2 | +0,00061 |
| subir del 10 al 9 | +0,00004 |

**La distancia a la plata (0,001) es menor que una sola promoción de puesto 2 a puesto 1.** No hace
falta un método nuevo: hacen falta una o dos cabezas más.

## Lo que valen los 50 puestos muertos recuperables

El hilo de experimentos midió que de los 15.175 puestos del panel solo **50 son recuperables** (el
pipeline ya desala y deduplica). Simulé qué aportan, usando la distribución de rangos del panel
(607 consultas, 326 en el puesto 1, 500 en el top-25) y los 50 muertos repartidos al azar entre
listas y puestos. Un muerto solo vale si está **por encima** de la respuesta:

| reparto de los rangos 2-25 | ΔMRR | sd |
|---|---|---|
| decae como 1/r | **+0,00021** | 0,00029 |
| uniforme | +0,00011 | 0,00014 |
| concentrado al fondo | +0,00007 | 0,00007 |

Cota superior absoluta, si los 50 cayeran justo encima de respuestas en el puesto 2: +0,0412.
No es el caso: con reparto realista queda en **+0,0002**, o sea **un 11 % de una sola promoción
de cabeza**.

## Conclusión operativa para mañana

1. **Limpiar los 50 puestos es gratis (Δ ≥ 0) pero no es la jugada.** Vale una décima parte de lo
   que hace falta. Hacerlo sí, en el mismo envío que otra cosa; gastar el día en ello, no.
2. **El envío de mañana tiene que atacar la primera candidata.** Es lo único cuyo tamaño alcanza:
   una cabeza vale 0,0018, la plata está a 0,001.
3. **Nada de esto se puede verificar.** La sd de la diferencia entre dos envíos en el privado es
   0,0105 (ronda 50). Una ganancia real de +0,0018 son **0,17 sd**: invisible. Tampoco en el
   público, donde la sd es 0,0231. A este margen **solo son racionales los cambios que no pueden
   perder**, porque ninguna medición distingue un +0,002 de un cero. Cualquier cambio que
   reordene (y por tanto pueda bajar una cabeza buena) es una moneda al aire con el mismo tamaño
   de efecto.
4. Corolario de la ronda 49: intercambiar el puesto 1 por el 2 cuesta `0,5·(p2 − p1)` por
   molécula. Solo conviene donde haya **evidencia independiente** de que la segunda es mejor, no
   por diversificar.

## Lo que esto deja en pie como candidatos reales para el último envío

- Promover cabezas con evidencia independiente de fuera del pipeline (lo de HSQC-Atlas, T-3/P-1),
  **solo en consultas sin coincidencia de biblioteca**, que es donde no se pisa nada bueno.
- Vaciar puestos muertos (C-13), como acompañante gratuito.
- No reescribir los SMILES del pool (ronda 52).

---

## CORRECCIÓN (2026-12-12, ronda 58) — error de unidades

Dije arriba que limpiar los 50 puestos muertos "no es la jugada" porque vale +0,0002 de MRR. Eso
es cierto en MRR y **falso en rango**. Con el tablero real (1.035 equipos empatados en 0,532,
bronce en el 730), un cambio Δ ≥ 0 contra ese bloque es estrictamente dominante: con probabilidad
**0,863** produce una mejora estricta en el privado y nos pone en el puesto **423 o mejor**; con
0,137 quedamos donde estamos. Nunca peor. Es la mejor jugada por hora que queda. Detalle en
`quincuagesimoctava_ronda_empate_de_mil_20261212.md`.
