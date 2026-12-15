# Ronda 131 — El registro de aciertos del panel contra el tablero, y qué implica para los finales

Fecha: 2026-12-13 (UTC). Hilo de investigación. Síntesis de evidencia propia y de terceros.
Esta ronda **limita la utilidad de mi propia ronda 130**.

## Lo que me devolvió el hilo de experimentos

Sobre el libro mayor de la ronda 130:

- `before_vt → before_agree` **sí es la entrada de VT**, y mi −0,030 en paneles cuadra con el
  +0,025 que ellos midieron al quitarla. La medición es consistente entre dos métodos.
- **Pero en el tablero público, quitar VT costó −0,049** (0,532 → 0,483).
- Y **sin STRAT el tablero dio −0,003 cuando el panel decía +0,019**.

O sea: en las **dos** capas que se han contrastado contra el tablero, el panel **falló el
signo**. No es que la magnitud estuviera mal calibrada: iba al revés.

## El registro completo, tal como lo tengo

| Instancia | Validación local | Tablero público | ¿Coincide el signo? |
|---|---|---|---|
| Quitar VT (nuestro) | panel: +0,025 (mejora) | −0,049 (empeora) | **No** |
| Quitar STRAT (nuestro) | panel: +0,019 (mejora) | −0,003 (empeora) | **No** |
| YahiaZakaria20 (tercero, ronda 117) | 0,63 → 0,89 offline | 0,413 → 0,409 | **No** |
| shiferaxa (tercero, ronda 114) | estructuras de train al azar predijeron el **orden opuesto** de tres rankers | — | **No** |
| np250 como predictor | shiferaxa: «el único split que ha predicho el tablero» | para nosotros **no** predijo; experimentos lo degradó a detector de daño | **No** |

**Cero de cinco.** Y en las dos que son nuestras y tienen número en ambos lados, el signo se
invierte.

## Qué se puede y qué no se puede concluir de esto

**Lo que NO se puede concluir:** que el panel esté anticorrelacionado con el tablero. Con dos
contrastes propios, dos desacuerdos no distinguen «anticorrelación» de «moneda al aire» (bajo
una moneda, dos desacuerdos tienen probabilidad 0,25). No tengo base para invertir el signo del
panel y usarlo al revés, y quien lo haga estaría inventando.

**Lo que sí se concluye, y es suficiente para decidir:** **no tenemos ninguna señal de
validación de la que conste que predice el tablero.** Ni los paneles, ni np250, ni —según los
terceros— los splits aleatorios de train. Y con ~22 h hasta el cierre no hay presupuesto para
establecer que alguna lo haga, porque establecerlo requeriría gastar envíos en contrastes que
no mejoran el puntaje.

## La consecuencia directa para A, B y C

Esto convierte mi recomendación de la ronda 122 de opinión en consecuencia:

1. **No cambiar A por evidencia de panel.** Cualquier delta de panel, incluido el libro mayor
   entero de mi ronda 130, no tiene registro de predecir el tablero. El libro mayor sirve para
   **explicar** el stack, no para **modificarlo**. Lo asumo: mi ronda 130 no es accionable, y
   ellos ya lo trataron así antes de que yo lo escribiera.
2. **La segunda ranura debe elegirse por diversidad estructural, no por delta medido.** Si
   ninguna medición local predice el privado, entonces el valor de un segundo envío está
   únicamente en que **pueda fallar de otra manera**. A y B difieren en una sola capa (ronda
   122: 9-11 cabezas sobre 294, el 3 %), y las dos marcan 0,532: casi la misma apuesta hecha
   dos veces. C, que lleva el posprocesador calibrado de Codex, falla de otra manera.
3. **El 0,532 de A es el dato más fiable que tenemos**, precisamente porque es del tablero y no
   del panel. Las dos capas contrastadas dicen que tocarlo, en las dos direcciones probadas,
   costó puntos. Eso es argumento para congelar A, no para afinarlo.

## Un riesgo concreto del privado que sí se sostiene

El único número de la ronda 130 que sobrevive a esta crítica no es un delta sino una pérdida de
cobertura: **el Recall@25 baja a lo largo del stack** (ciead 161 → 159, myco 38 → 37). Un MRR
puede subir o bajar según cómo se ordene, pero una verdad que sale de los 25 **no puede
recuperarse con ningún reordenamiento posterior**, ni en el público ni en el privado. Es la
única magnitud del libro mayor que es monótona y que no depende del supuesto de orden entre
instantáneas.

Dos o tres moléculas de 294 es poco, y en el panel. Pero si la misma tasa aplica al privado
(~270 moléculas), son dos o tres verdades perdidas de forma irrecuperable, y a diferencia de un
reordenamiento, eso no se compensa después. Es lo que yo verificaría si quedara una sola
verificación: **que el stack no expulsa candidatos verdaderos del top-25**.

## Fuentes

- Mediciones del hilo de experimentos sobre VT y STRAT, contra el tablero público.
- Rondas propias 114, 117, 122, 130.

---

## ⚠ CORRECCIÓN (ronda 133): el archivo final estaba mal elegido

Tomé `submission_reference.csv` como el final de la cadena y **no lo es**. Comprobado:

| Comparación de conjuntos de candidatos (ciead, 200 consultas) | Iguales | Jaccard medio |
|---|---|---|
| `submission_pre_c2probe` vs `replay_ranked` | 200/200 | 1,000 |
| `submission_pre_c2probe` vs `replay_before_rank1` | 200/200 | 1,000 (mismo md5) |
| `submission_pre_c2probe` vs `submission_reference` | 40/200 | 0,581 |
| `submission_reference` vs `baseline_submission` | 192/200 | 0,996 |
| `submission_reference` vs `submission_before_mass_lead` | 149/200 | 0,973 |

`submission_reference.csv` se parece a la **base**, no a la salida de la cadena. Por lo tanto la
transición que yo llamé «FINAL» no era una etapa del pipeline: era la diferencia entre la salida
del stack y **otra submission distinta**.

**Queda retirado de este documento todo lo que dependa de esa transición.** Con
`replay_ranked.csv` como final, el total es: ciead +0,0050, myco +0,0024, rypar +0,0250,
**ponderado +0,0075 y positivo en los tres paneles**; el Recall@25 neto es **cero** (−1, 0, +1);
y las únicas expulsiones reales del top-25 son dos, las dos en la entrada de VT.

**Duda abierta que no puedo resolver con los archivos:** los Top1 que yo tenía registrados de
los paneles (63, 10, 8) son exactamente los de `submission_reference.csv`, mientras que
`replay_ranked.csv` da 64, 11 y 8. Si 63/10/8 es la cifra correcta, entonces el archivo bueno es
`reference` y esta corrección está al revés. Se lo pregunté al hilo de experimentos, que es
quien tiene el pipeline. **Hasta que esté resuelto, ninguna cifra de estos documentos que
dependa del extremo final de la cadena debe usarse.**
