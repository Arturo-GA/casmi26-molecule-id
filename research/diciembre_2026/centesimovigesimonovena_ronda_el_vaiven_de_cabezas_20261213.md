# Ronda 129 — Todo el movimiento de cabezas del stack suma cero, y tira la verdad 11 veces

Fecha: 2026-12-13 (UTC). Hilo de investigación. **Medición propia** sobre las instantáneas por
capa que ya están en el repositorio, con control aritmético que cuadra.

## Qué medí y con qué

En `experiments/sesion_20261208/.../results/` de los tres paneles hay una instantánea del
`submission.csv` **antes de cada capa**. Reconstruí la secuencia de cabezas de cada consulta a
lo largo de la tubería, de `submission_before_mass_lead.csv` a `submission_reference.csv`, y
clasifiqué cada consulta comparando la cabeza inicial, las intermedias y la final contra la
verdad del panel (`truth_metric_key`, el InChIKey14 ya canonicalizado que traen los labels).

**Control aritmético:** aciertos reconstruidos por panel = ciead 58+4+1 = **63**, myco 10 =
**10**, rypar 6+2 = **8**. Coinciden exactamente con los Top1 que ya teníamos de los tres
paneles. La reconstrucción es correcta.

## 1. Cuántas veces se mueve la cabeza, y en qué etapa

| Transición (ciead, 200 consultas) | Cabezas que cambian |
|---|---|
| before_mass_lead → pre_n1c | 5 |
| pre_n1c → pre_n1c_dl1 | 3 |
| pre_apex_extlib → pre_p5tail | 8 |
| before_vt → before_agree | 9 |
| **pre_e160 → pre_strat** | **21** |
| pre_strat → pre_c2probe | 6 |
| **pre_c2probe → FINAL** | **28** |
| *total* | **80** |

Las 21 de `pre_e160 → pre_strat` coinciden con `fc_r1_moved = 21` del recibo, lo que confirma
que esa transición es la capa FC.

myco: 3 + 1 + 5 + 10 = **19** movimientos sobre 51 consultas.
rypar: 3 + 5 + 3 + 2 + 6 + 18 = **37** sobre 43 consultas.

## 2. El vaivén: casi todo movimiento múltiple es una reversión

| Panel | Consultas | Con ≥1 movimiento | Con **reversión** (la cabeza vuelve a una ya abandonada) |
|---|---|---|---|
| ciead | 200 | 40 | **35** |
| myco | 51 | 10 | **9** |
| rypar | 43 | 18 | **18** |
| total | 294 | 68 | **62** |

Y los pares culpables en ciead (se va → vuelve):

| Se va en | Vuelve en | Consultas |
|---|---|---|
| pre_apex_extlib→pre_p5tail | pre_c2probe→FINAL | 7 |
| before_vt→before_agree | pre_e160→pre_strat | 6 |
| pre_e160→pre_strat | pre_c2probe→FINAL | 6 |
| pre_e160→pre_strat | pre_strat→pre_c2probe | 6 |
| before_mass_lead→pre_n1c | pre_c2probe→FINAL | 5 |
| pre_n1c→pre_n1c_dl1 | pre_c2probe→FINAL | 3 |
| before_vt→before_agree | pre_c2probe→FINAL | 2 |
| pre_apex_extlib→pre_p5tail | pre_e160→pre_strat | 1 |

Dos lecturas concretas:

- **23 de los 28 movimientos de la última etapa son reversiones**: la última capa gasta casi
  toda su actividad sobre la cabeza devolviendo cabezas que capas anteriores habían cambiado.
- **12 de los 21 movimientos de FC (57 %) se deshacen después**, 6 por la etapa inmediatamente
  siguiente —que tiene exactamente 6 movimientos, o sea que **los usa todos en deshacer la
  anterior**— y 6 más al final.

## 3. El resultado que importa: el saldo es cero

Clasificación de las 294 consultas etiquetadas:

| Clase | ciead | myco | rypar | **Total** |
|---|---|---|---|---|
| Sin movimiento, acierta | 58 | 10 | 6 | 74 |
| Sin movimiento, falla | 102 | 31 | 19 | 152 |
| **Se movió y GANÓ la cabeza** | 1 | 0 | 0 | **1** |
| **Se movió y PERDIÓ la cabeza** | 0 | 1 | 0 | **1** |
| Acierta al principio y al final (se fue y volvió) | 4 | 0 | 2 | 6 |
| **Pasó por la verdad en una etapa intermedia y la dejó ir** | 9 | 0 | 2 | **11** |
| Nunca acierta | 26 | 9 | 14 | 49 |

**Todo el movimiento de cabezas de todo el stack, sobre 294 consultas etiquetadas, da +1 −1 =
cero cabezas netas. Y en 11 consultas la verdad llegó a ser la cabeza en alguna etapa
intermedia y el stack la movió fuera.**

Las tres lecturas coinciden en dirección (ninguna gana), que es lo que pide nuestra regla de
tres ejes.

## 4. Qué NO dice esto

Esto es importante y lo pongo antes que cualquier conclusión:

- **Es sólo la cabeza, no el MRR@25.** Una capa puede ganar MRR moviendo un 3 → 2 sin tocar la
  cabeza, y eso aquí no se ve. Esta medición **no dice que las capas no sirvan**; dice que su
  efecto **neto sobre el Top1 de nuestros paneles es cero**.
- «Inicial» es la primera instantánea, que ya es el producto de la base pública 0,531. «Falla
  al principio» significa falla después de la base, no desde cero.
- Los cambios se cuentan sobre la **cadena SMILES**, no sobre InChIKey14. Un cambio podría ser
  un tautómero del mismo key y no mover el puntaje. La ronda 77 encontró 0 duplicados de key
  entre los 4945 candidatos de ciead, lo que reduce la preocupación pero no la elimina.
- «Pasó por la verdad» se cuenta en cualquier instantánea intermedia. Que una capa pusiera la
  verdad arriba un momento no significa que la pusiera por la razón correcta.

## 5. Cómo encaja con la ronda 127

Encaja perfectamente, y por eso me lo creo más. En la 127 calculé que con `w_log = 0,31` mover
un candidato del puesto 2 al 1 pide un salto de `sig` de 2,236, y que además KEEP1 lo prohíbe
de forma estricta. O sea: **la fusión no puede mover la cabeza, por construcción.** Las cabezas
las mueven las otras capas (mass_lead, N1C, P5tail, AGREE, FC, C2, la final), y esas, medidas
aquí, suman cero y descartan la verdad 11 veces.

## 6. Consecuencia para la decisión de finales

Para ~21 % de las consultas (62 de 294) la cabeza final no la decide un margen de evidencia:
la decide **el orden en que corren las capas**, porque una la cambia y otra la devuelve. Eso
explica mecánicamente algo que veníamos arrastrando: **los deltas por capa medidos en paneles
no son aditivos**, porque varias capas se pisan la misma molécula.

Y refuerza, por un camino independiente, lo que dije en la ronda 122: A y B difieren en una
sola capa de este conjunto que se pisa a sí mismo, así que su diferencia en privado es todavía
menos informativa.

## Fuentes

- Instantáneas por capa de los tres paneles en `experiments/sesion_20261208/`
  (`exp03/base531/ciead/results`, `exp07/base531/results`, `exp03/base531/results`).
- Etiquetas: `exp03/panel/ciead/labels.json` (200), `exp07/myco_panel/labels.json` (51),
  `exp03/panel/labels.json` (43), campo `truth_metric_key`.
- Scripts: `/tmp/r129.py`, `/tmp/r129b.py`, `/tmp/r129c.py`, `/tmp/r129d.py`.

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
