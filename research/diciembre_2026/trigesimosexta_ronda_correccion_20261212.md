# Ronda 36 — Me corrijo: el 114 de 190 no dice lo que dije, y los paneles están limpios

Fecha: 2026-12-12. Todo lo de esta ronda sale de leer ficheros que ya estaban en el repo. Dos
cosas: una corrección mía que debilita mis rondas 29 a 31, y un resultado de validez que es bueno.

## 1. Corrección: el 114 de 190 de `exp57`

Lo usé en las rondas 29, 30 y 35 como "ICEBERG resuelve el 60 % de los isómeros de igual
fórmula", y lo presenté como el sitio donde está nuestro margen. Al leer
`exp57/RESULTADOS.md` completo, el número **no dice eso**:

- Las 190 consultas son **productos naturales de Enveda**, del lado de entrenamiento, no de un
  panel limpio.
- Es un **ensayo condicional con la respuesta presente a propósito**: textualmente, *"Se incluye
  deliberadamente la respuesta conocida para medir discriminación estructural"*, con las
  estructuras de las 210 consultas fijadas y 6 434 filas de candidatos.
- Su MRR@25 es **0.70083**, que no es comparable con el leaderboard ni con nuestros paneles: es
  un conjunto cerrado donde la verdad siempre está.

La lectura honesta: en un conjunto cerrado con la respuesta presente, ICEBERG pone la verdad
primera en 114 de 190 casos. Es una medición de componente útil, **no** evidencia de que
discrimine isómeros de forma transferible al test oculto. Mi marco de las rondas 29 a 31 estaba
mal apoyado y lo retiro.

## 2. Y hay un contraejemplo directo en el mismo experimento

`exp57` ajustó las intensidades de ICEBERG a Enveda. El coseno del espectro verdadero **mejoró**,
de 0.42654 a 0.43776, con IC95 por familia [+0.00643, +0.01617]. Y en el mismo movimiento:

| Panel | Primeros puestos del predictor solo | Cambio de MRR@25 final |
|---|---|---|
| Rypar, 43 | 9 → 8 | **−0.00194** |
| CIeaD, 200 | 51 → 45 | **−0.00708** |
| Myco, 51 | 13 → 14 | +0.02790 |
| MFSA, 40 | 6 → 5 | 0.00000 |

Y en el ensayo de isómeros: primeros puestos **de 114 a 108**, MRR de 0.70083 a 0.67362,
diferencia −0.02721 con IC por esqueleto [−0.04867, −0.00705].

La frase del informe lo resume mejor que yo: *"La mejora de coseno del espectro verdadero
coexistió con peor discriminación entre isómeros."*

**Esto desmonta el razonamiento central de mi ronda 29.** Yo argumenté que unos pesos de ICEBERG
con mejor top-1 y mejor coseno en MassSpecGym mejorarían nuestra discriminación de isómeros. Aquí
hay un contraejemplo medido en nuestros propios datos: el coseno subió y la discriminación de
isómeros bajó, con intervalos que no cruzan cero. Mejor predicción del espectro no implica mejor
ordenamiento de isómeros. Así que la propuesta de cambiar a los pesos MassSpecGym pierde su
argumento principal, independientemente de que DGL ya la hubiera cerrado por la vía técnica.

## 3. La buena noticia: los paneles están limpios, verificado

`exp03/panel/overlap_census.json` y sus equivalentes traen, por molécula, `in_train` y las filas
de referencia por biblioteca (`gnps`, `massbank`, `delta`). Lo cruzé con las moléculas realmente
seleccionadas:

| Panel | Censadas | Seleccionadas | En el train oficial | Con referencia GNPS/MassBank |
|---|---|---|---|---|
| Rypar | 366 | 43 | **0** | **0** |
| CIeaD | 1 868 | 200 | **0** | **0** |
| reserva | 10 | 4 | 0 | 0 |
| **lichen_esters** | 313 | 313 | **313** | 5 |

Los dos paneles principales, los 43 + 200 = 243 con los que se toman las decisiones, están
limpios en los dos criterios: ninguna molécula está en el `train.parquet` oficial y ninguna tiene
espectros de referencia en GNPS ni en MassBank. Esto responde en positivo la preocupación que
levanté en la ronda 35: **esos paneles no pueden estar midiendo memorización de espectros de
referencia**, y por eso mis números de la ronda 27 (8 aciertos, 14 recuperables, 21 ausentes) se
sostienen.

Queda el escollo más fino del artículo de la ronda 35, los **análogos cercanos** con Tanimoto
≥ 0.7 en los datos de entrenamiento, que el censo no mide. Pero la contaminación directa está
descartada.

**Aviso sobre `lichen_esters`**: sus 313 moléculas están **todas** en el train oficial. Si alguna
conclusión se apoyó en ese conjunto, mide memorización. No es necesariamente un error, puede
haberse construido así a propósito como conjunto del lado de train, pero conviene que no se
confunda con los paneles de decisión.

## 4. Qué queda en pie después de esta corrección

| Idea mía | Estado |
|---|---|
| Z-1, Z-2, Z-3 (fragmentos a mano) | Cerradas por medición de experimentos y por literatura |
| Movilidad iónica | Cerrada por reglas del test |
| Precomputar puntajes del simulador | Cerrada: hay rerun sobre test oculto |
| Pesos MassSpecGym de ICEBERG 2.1 | Cerrada por DGL, **y ahora también sin argumento**: mejor coseno no dio mejor discriminación de isómeros |
| **Alias de los dos aductos** `[M-2H2O+H]+` y `[M+CH2O2-H]-` | **Abierta** |
| **Correspondencia del mapa de aductos negativos con los pesos** | **Abierta** |
| **Consultas perdidas por presupuesto de tiempo del simulador** | **Abierta** |
| **Forma de `collision_energy_ev` y qué recibe el modelo** | **Abierta** |

Las cuatro abiertas son verificaciones de cobertura, sin cómputo ni cupo, y ninguna depende del
razonamiento que acabo de retirar.

## 5. Lo que no sé

- No sé si las 190 de `exp57` están en el `train.parquet` oficial; el informe dice que son de
  Enveda y que se excluyeron identidad y esqueleto genérico del ajuste, lo que es un control del
  ajuste, no una garantía de que ICEBERG no las viera en su preentrenamiento.
- El censo no mide análogos cercanos, solo identidad.
- No he verificado para qué se usó `lichen_esters`.
