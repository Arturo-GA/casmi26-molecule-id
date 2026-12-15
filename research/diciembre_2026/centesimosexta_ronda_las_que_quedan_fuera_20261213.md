# Rondas 106-107 — Las 77 verdades que quedan fuera de los 25

Fecha: 2026-12-13. Cálculo propio sobre los archivos congelados de la base 0.531.
Paneles limpios CIeaD 200, myco 51, rypar 43.

## Ronda 106 — ¿Es falta de catálogo o es orden?

En los tres paneles hay 77 consultas donde la verdad **no aparece en los 25 candidatos**
(CIeaD 41, myco 14, rypar 22). Hasta ahora las contaba como falta de cobertura. La pregunta
de esta ronda: ¿están esas verdades en las listas de motor, que son más profundas que 25
(Motor 1 mediana 60, Motor 2 mediana 40)?

| Panel | fuera de los 25 | en el Motor 1 | en el Motor 2 | **en algún motor** | en ninguno |
|---|---|---|---|---|---|
| CIeaD | 41 | 19 | 7 | **20 (49 %)** | 21 |
| myco | 14 | 5 | 2 | **6 (43 %)** | 8 |
| rypar | 22 | 2 | 2 | **3 (14 %)** | 19 |
| total | 77 | 26 | 11 | **29 (38 %)** | 48 |

**El 38 % de lo que contábamos como falta de cobertura es en realidad un problema de orden:
el candidato correcto estaba en una lista de motor y el pipeline lo dejó fuera de los 25.**

Y no siempre estaba hundido en la lista. Algunos ejemplos de CIeaD con la posición dentro
de la lista del motor y la longitud de esa lista: `BT_9da959046794a42e8e9b` en el puesto 3 de
6 del Motor 1; `BT_4dd1f132d3f8f47e8892` en el 4 de 60; `BT_40f6900c83369579ca8c` en el 3 de
40 del Motor 2; `BT_d46d7eac7c887908d754` en el 10 de 60. En myco, `BT_10d191430219d04e28c7`
en el 12 de 40 del Motor 2 y `BT_26edffed576dbfc2e4c0` también en el 12 de 40.

**Un candidato que un motor pone en su top-10 y que termina fuera de los 25 finales es una
anomalía**, no un ajuste fino de orden. Lo señalo como posible defecto del pipeline, no como
política.

La lectura por panel también importa: en rypar sólo 3 de 22 están en algún motor, así que
**rypar sí es un problema de catálogo de verdad**, mientras que CIeaD es mitad y mitad. Eso
matiza la conclusión de la ronda 81, donde el techo de cobertura de rypar (+0,5116) parecía
todo catálogo: la mitad de ese techo sigue siendo catálogo, pero en CIeaD casi la mitad del
techo de cobertura es alcanzable sin ampliar nada.

## Ronda 107 — Reservar los últimos puestos para los motores no sirve

Política probada: rellenar los últimos K puestos de la lista con los candidatos mejor
posicionados de cada motor que no estén ya dentro de los 25, alternando entre motores.

| K | CIeaD Δ | myco Δ | rypar Δ | ponderado | rescata | pierde |
|---|---|---|---|---|---|---|
| 2 | +0,00021 | −0,00082 | −0,00093 | **−0,00014** | 3 | 4 |
| 3 | +0,00024 | −0,00167 | −0,00093 | **−0,00026** | 3 | 5 |
| 5 | +0,00090 | −0,00089 | −0,00093 | **+0,00032** | 7 | 5 |

**No sirve.** El motivo es aritmético: una verdad rescatada al puesto 24 vale 0,0417, mientras
que una verdad desplazada desde el puesto 21 o 22 cuesta casi lo mismo. El intercambio es
neutro y en myco y rypar sale negativo. La política queda cerrada.

## Lo que queda vivo de estas dos rondas

1. **El dato de diagnóstico**: 29 de 77 ausencias no son ausencias de catálogo. Cambia cómo
   hay que leer el techo de cobertura de la ronda 81.
2. **La anomalía**: candidatos en el top-10 de un motor que desaparecen de los 25. Merece una
   mirada al código, no una política de reordenamiento.
3. **El matiz por panel**: rypar es catálogo (3 de 22), CIeaD es orden tanto como catálogo
   (20 de 41). Un panel no habla por el otro ni aquí.

## Límites

- Las listas de motor que leo son las guardadas, no necesariamente la profundidad completa
  que el pipeline consideró. Que una verdad no esté en ellas no prueba que el catálogo no la
  tenga; prueba que no llegó a la lista guardada.
- Todo medido sobre la base 0.531 congelada con RDKit 2026.09.3, no el 2026.03.3 del scorer.

---

## Corrección, ronda 108 — Retiro la «anomalía» de la ronda 106

Fui a verificar la anomalía antes de insistir con ella y se cae. `engine1_initial_provenance.json`
declara, textualmente, la etapa de ese archivo:

> «Initial frozen Engine 1 ordered shortlist **before physical re-ranking and P5 expansion**»

y su `source_field` es `base_tail`. Es decir que **el orden que leo en la lista del Motor 1 es
anterior al reordenamiento físico**. Un candidato en el puesto 3 o 10 de esa lista no es un
candidato que el pipeline «debería» haber conservado: es un candidato que todavía no había sido
evaluado por la etapa que decide. Mi lectura de «un top-10 que desaparece es una anomalía» era
incorrecta y la retiro.

**Qué sobrevive de la ronda 106.** El hallazgo de pertenencia, que no depende del orden: 29 de
las 77 verdades ausentes de los 25 **estaban en el material que el pipeline manejó** (CIeaD 20
de 41, myco 6 de 14, rypar 3 de 22). Eso sigue cambiando la lectura del techo de cobertura: en
CIeaD casi la mitad de ese techo no requiere ampliar el catálogo, y en rypar sí.

Lo que ya no puedo decir es que el pipeline las descartó mal. Puede haberlas descartado con
toda la razón en el reordenamiento físico. Para saberlo haría falta el estado posterior a la
fusión y a la expansión P5, que es exactamente lo que pedí en la ronda 94 y sigue sin existir.
