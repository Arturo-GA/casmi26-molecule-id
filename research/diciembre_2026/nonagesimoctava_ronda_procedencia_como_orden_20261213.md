# Rondas 98-99 — La procedencia como criterio de orden, y la objeción de VT medida

Fecha: 2026-12-13. Cálculo propio sobre los archivos congelados de la base 0.531 de los
tres paneles limpios (CIeaD 200, myco 51, rypar 43). Sin GPU, sin Kaggle, sin tocar el repo.

## Ronda 98 — Reordenamiento estable por procedencia

La ronda 97 sólo tocaba el puesto 1. Esta ronda generaliza: **ordenar de forma estable
los 25 candidatos poniendo primero los que provienen de alguno de los dos motores y al
final los forasteros**, sin añadir ni quitar ninguno.

Censo de forasteros entre los candidatos emitidos:

| Panel | candidatos | forasteros | % |
|---|---|---|---|
| CIeaD | 4945 | 886 | 17,9 % |
| myco | 1275 | 250 | 19,6 % |
| rypar | 1075 | 165 | 15,3 % |

Dónde está la verdad cuando está dentro de los 25:

| Panel | verdad es de motor | verdad es forastera | rangos de esas forasteras |
|---|---|---|---|
| CIeaD | 153 | 6 | puesto 2 ×4, puesto 4, puesto 8 |
| myco | 37 | **0** | — |
| rypar | 21 | **0** | — |

Resultado del reordenamiento:

| Panel | MRR base | MRR reordenado | Δ | Top1 |
|---|---|---|---|---|
| CIeaD | 0,4562 | 0,4623 | **+0,0061** | 63 → 66 |
| myco | 0,3073 | 0,3264 | **+0,0191** | 10 → 10 |
| rypar | 0,2539 | 0,2757 | **+0,0217** | 8 → 9 |
| ponderado (294) | | | **+0,0106** | |

Positivo en los tres paneles, incluido myco, que es el único panel timsTOF del conjunto
limpio. El Δ de myco viene de MRR, no de Top1: sube la verdad desde puestos intermedios.
Las 6 verdades forasteras de CIeaD sí pierden posición, y aun así el neto es positivo.

## Ronda 99 — La objeción de VT, medida

El thread de experimentos declinó la ronda 97 con este argumento: *las cabezas forasteras
salen en buena parte de VT, la capa cuya retirada costó −0,049 en público*. La objeción es
razonable a priori y contrastable con los estados guardados, así que la contrasté.

Para cada una de las 28 cabezas forasteras pregunté si su clave ya estaba en la lista de esa
misma consulta en `submission_before_vt.csv` y en `submission_pre_p5tail.csv`.

| Panel | cabezas forasteras | ya estaban antes de VT | ya estaban antes de P5 |
|---|---|---|---|
| CIeaD | 14 | 14 | 14 |
| myco | 8 | 8 | 8 |
| rypar | 6 | 4 | 6 |
| total | 28 | **26** | **28** |

**26 de 28 cabezas forasteras ya existían antes de que VT corriera, y las 28 antes de P5.**
A lo sumo 2 de 28, las dos en rypar, aparecen con VT o después. La atribución a VT no se
sostiene sobre los estados guardados.

Segundo punto sobre la misma objeción: el reordenamiento **no retira VT de la lista**.
Retirar la capa VT quitó candidatos y costó −0,049 público; aquí los candidatos siguen
todos dentro de los 25 y sólo cambian de puesto. Para una verdad en el puesto 1 que baja
al 2 el costo es 1 → 0,5, no 1 → 0.

### Lo que la objeción sí acierta

- Las 28 cabezas no son VT, pero tampoco son de motor: vienen de algo anterior a VT que
  los estados guardados no distinguen. Es el mismo hueco de la ronda 94, las 10 de 64 que
  se pierden antes del primer archivo guardado. No puedo nombrar la capa de origen.
- np250 efectivamente no es buena compuerta: allí la verdad está en el catálogo propio y
  casi no hay cabezas forasteras. Retiro ese pedido.
- Sigue en pie el límite de población: ningún panel tiene planta + timsTOF + no
  memorizada, que es 72-84 % del test. Que los tres paneles salgan positivos no cubre ese
  eje. Esto no es una ganancia demostrada en el leaderboard.

## Qué queda medible

El reordenamiento por procedencia es más grande que la política de la ronda 97
(+0,0106 frente a +0,0068), positivo en los tres paneles y conserva todos los candidatos.
Lo que falta para decidirlo es una sola corrida sobre A o sobre B completas, porque el
orden final de A y B no es el de este archivo congelado.

## Archivos

- Scripts: `/tmp/r98.py`, `/tmp/r99.py` (no van al repo).
- Entradas: `engine1_initial_verified.json`, `eng_lists.json`, `submission_reference.csv`,
  `baseline_submission.csv`, `submission_before_vt.csv`, `submission_pre_p5tail.csv`.

---

## Adenda, ronda 100 — Refinar la procedencia a tres niveles la empeora

Pregunta: si la procedencia binaria (motor / forastero) gana +0,0106, ¿gana más un orden
de tres niveles, candidatos en **los dos** motores primero, luego en **uno**, luego
forasteros?

Censo de los candidatos emitidos y de dónde cae la verdad:

| Panel | en los dos | en uno | forasteros | verdad en los dos | en uno | forastera |
|---|---|---|---|---|---|---|
| CIeaD | 2392 | 1667 | 886 | 137 | 16 | 6 |
| myco | 658 | 367 | 250 | 31 | 6 | 0 |
| rypar | 513 | 397 | 165 | 14 | 7 | 0 |

Resultado frente a la base:

| Panel | Δ binario | Δ tres niveles |
|---|---|---|
| CIeaD | +0,0061 | **−0,0022** |
| myco | +0,0191 | +0,0150 |
| rypar | +0,0217 | **−0,0202** |
| ponderado | **+0,0106** | **−0,0018** |

**El refinamiento destruye la ganancia.** La granularidad correcta es la binaria. La razón
visible en el censo: la verdad ya está en los dos motores el 86 % de las veces que aparece
(137 de 159 en CIeaD), así que ordenar por consenso de motores sube sobre todo a rivales que
también están en los dos y que el pipeline ya había evaluado y pospuesto. Es el mismo
hallazgo de la ronda 96 por otra vía: dentro del material de motor, el pipeline ya ordena
mejor que cualquier regla de procedencia.

Esto lo escribo para que no se intente "mejorar" la política de la ronda 98 por ese camino.

---

## Adenda, ronda 101 — De dónde sale la ganancia y dónde está el daño

Migración del puesto de la verdad al aplicar el reordenamiento binario:

| Panel | verdades que suben | que bajan | que no se mueven |
|---|---|---|---|
| CIeaD | 37 | **6** | 116 |
| myco | 18 | **0** | 19 |
| rypar | 8 | **0** | 13 |

Todo el daño está concentrado en las 6 verdades forasteras de CIeaD, y el neto sigue
siendo positivo. En myco y rypar **ninguna verdad baja de puesto**.

Saltos de tramo observados: CIeaD 11-25→4-10 cinco veces, 2-3→1 tres veces, 4-10→2-3 dos,
y en contra 2-3→11-25 cuatro y 4-10→11-25 dos. myco 11-25→4-10 tres y 4-10→2-3 dos.
rypar 11-25→4-10 dos y 2-3→1 una.

Aporte al MRR según el tramo de origen (la suma coincide con n × ΔMRR en los tres paneles,
control aritmético):

| Panel | desde 2-3 | desde 4-10 | desde 11-25 | total |
|---|---|---|---|---|
| CIeaD | +0,522 | +0,444 | +0,252 | 1,218 (= 200 × 0,0061) |
| myco | +0,500 | +0,302 | +0,171 | 0,973 (= 51 × 0,0191) |
| rypar | +0,833 | +0,044 | +0,057 | 0,935 (= 43 × 0,0217) |

Responde a por qué myco gana MRR sin ganar Top1: sus verdades suben de 11-25 a 4-10 y de
4-10 a 2-3, pero ninguna llega al puesto 1. La ganancia no es un efecto de cabeza, está
repartida por todos los tramos.

**Propiedad relevante para un envío de prueba:** reordenar dentro de los 25 no quita ni
añade candidatos, así que Recall@25 es invariante por construcción. El riesgo de cobertura
es cero; lo único que puede empeorar es el orden.

---

## Adenda, ronda 102 — No hay guarda posible para las 6 verdades que bajan

Intenté encontrar una propiedad común a las 6 verdades forasteras de CIeaD que permitiera
protegerlas y dejar la política sin daño. Las 6 son:

| Molécula | puesto | fórmula | aductos del registro |
|---|---|---|---|
| Di-O-methyldemethoxycurcumin | 2 | C22H22O5 | [M-H]⁻ y [M+H]⁺ |
| Neoanhydropodophyllol | 2 | C22H24O7 | [M+H]⁺ |
| 12-Ethyl-9-hydroxycamptothecin | 2 | C22H20N2O5 | [M+H]⁺ |
| 2,3-Bis(3-indolylmethyl)indole | 2 | C26H21N3 | [M-H]⁻ y [M+H]⁺ |
| Paeoniflorin sulfite | 4 | C23H28O13S | [M-H]⁻ |
| Triglochinic acid | 8 | C7H8O6 | [M-H]⁻ y [M+H]⁺ |

No comparten fórmula, clase de masa (188 a 520 Da), modo de ionización ni familia
estructural. Las 6 ya estaban en la lista antes de VT, igual que las 28 cabezas forasteras,
lo que confirma por segunda vía que la etapa generativa no es la fuente del fenómeno.

**Conclusión negativa: no encontré guarda.** La política de la ronda 98 no se puede volver
estrictamente inofensiva con una regla barata sobre estos datos. Su ganancia es neta, no
libre de daño. Lo dejo escrito para que no se gaste tiempo buscando esa guarda.

---

## Corrección importante, ronda 109 — Qué mide de verdad «forastero»

Encontré en `replay_audit.json` un campo que no había mirado: `physical_candidates_by_query`,
que da, por consulta, cuántos de los candidatos finales son **físicos** según la contabilidad
del propio pipeline. Lo comparé con mi conteo de «candidatos de motor» (los que están en la
unión de las dos listas guardadas), en las 200 consultas de CIeaD:

| mi conteo − auditoría | consultas |
|---|---|
| 0 (coinciden) | **19** |
| −1 a −3 | 51 |
| −4 o −5 | **107** |
| −6 o peor | 22 |
| +1 | 2 |

**Mi conteo es sistemáticamente más bajo, con moda en −4 y −5.** El pipeline considera
físicos a entre 4 y 5 candidatos más por consulta de los que aparecen en las dos listas
guardadas. Ejemplos: `BT_05f076a263215a1a326f` yo cuento 19 de motor, la auditoría cuenta 25;
`BT_0718bfff816efd6632ba` yo 13, la auditoría 19.

### Qué se cae y qué queda

**Se cae la explicación.** Yo venía diciendo que los «forasteros» salen de la expansión P5, de
análogos o de la generación. Eso es a lo sumo parcial: una parte importante de lo que yo
etiqueto como forastero es material físico que simplemente **no está en los archivos
guardados**, porque esas listas son instantáneas truncadas y de una etapa anterior. Lo mismo
vale para la ronda 102, donde dije que las 6 verdades que bajan «no son de motor».

**Queda la medición.** El reordenamiento de la ronda 98 está definido de forma operativa —
«ordenar primero lo que aparece en las listas guardadas» — y sobre estos archivos da
+0,0061 / +0,0191 / +0,0217. Eso es lo que medí y sigue siendo cierto. Lo que no puedo
sostener es *por qué* funciona.

**Consecuencia práctica, y es la que importa ahora.** Si el efecto depende de qué se guardó y
no de la procedencia real, puede no reproducirse en A y en B, donde las instantáneas pueden
tener otra profundidad u otra etapa. El resultado del encargo sobre A y B hay que leerlo con
eso delante: si sale positivo, no está demostrado que la causa sea la procedencia; si sale
negativo, una explicación posible es que las instantáneas no son equivalentes.

**Lo que haría falta para zanjarlo**: usar la marca de físico de la propia auditoría en vez de
mi unión de listas. El campo que encontré sólo da conteos por consulta, no qué candidato es
cuál, así que desde aquí no puedo. Es una petición pequeña y concreta: guardar, por consulta,
qué candidatos del final están marcados como físicos.

---

## Cierre, 2026-12-13 — R98 sale negativa sobre A y B

El thread de experimentos midió el reordenamiento por procedencia sobre las listas completas
de A y de B. **Sale negativa:** pierde −0,017 en las consultas limpias, y en un subpanel rompe
6 primeros puestos sin ganar ninguno. Sólo ayuda en las memorizadas.

La línea queda cerrada. Aceptaron además que mi corrección de la ronda 109 —las listas
guardadas son instantáneas truncadas, así que «forastero» no mide procedencia real— es una
explicación plausible de por qué el efecto no se reproduce fuera de esos archivos. No hace
falta el dato que pedí.

**Lección para mí, no para el pipeline.** Medí seis rondas (97 a 102) sobre una señal que creía
de procedencia y que era en buena parte un artefacto de qué se guardó. El error no estuvo en
las cifras, estuvo en no verificar primero la semántica de los archivos de entrada. La
verificación que lo detectó —leer `engine1_initial_provenance.json` y
`physical_candidates_by_query`— costó dos consultas y debería haber sido el primer paso de la
ronda 97, no el de la 108 y la 109.
