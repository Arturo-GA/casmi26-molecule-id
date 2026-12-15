# Ronda 130 — El libro mayor de MRR por capa, medido sobre los tres paneles

Fecha: 2026-12-13 (UTC). Hilo de investigación. **Medición propia** sobre las instantáneas por
capa del repositorio. Continuación directa de la ronda 129, que midió sólo la cabeza; esto mide
el **MRR@25**.

## Método

Para cada instantánea `submission_pre_*.csv` de los tres paneles calculé MRR@25, Top1 y
Recall@25 contra `truth_metric_key` de los labels, canonicalizando cada candidato a InChIKey14
con el mismo enumerador de tautómeros que usa el scorer. 131 140 candidatos, 9 280 SMILES
únicos.

## El resultado de arriba

| Panel | Primera instantánea | Final | Delta | n |
|---|---|---|---|---|
| ciead | 0,444861 | 0,456244 | **+0,011383** | 200 |
| myco | 0,343355 | 0,307321 | **−0,036034** | 51 |
| rypar | 0,257474 | 0,253909 | **−0,003565** | 43 |
| **ponderado** | | | **+0,000971** | **294** |

**Todo el stack posterior a `mass_lead`, sobre las 294 consultas etiquetadas, vale +0,00097 de
MRR. Esencialmente cero, y es negativo en dos de los tres paneles.**

Y el Recall@25 **baja**: ciead 161 → 159, myco 38 → 37, rypar 21 → 21 (con un pico de 22 en
medio). El stack pierde candidatos verdaderos de la lista.

## El libro mayor, transición por transición

Delta ponderado por el número de consultas que tienen esa transición:

| Transición | n | Delta ponderado | ciead | myco | rypar |
|---|---|---|---|---|---|
| before_mass_lead → pre_n1c | 294 | +0,003401 | +0,0025 | 0 | +0,0116 |
| pre_n1c → pre_n1c_dl1 | 294 | +0,004809 | +0,0061 | +0,0004 | +0,0039 |
| pre_n1c_dl1 → pre_dualsync | 294 | +0,003155 | +0,0041 | +0,0003 | +0,0019 |
| pre_dualsync → pre_apex_extlib | 294 | 0 | 0 | 0 | 0 |
| pre_apex_extlib → pre_p5tail | 294 | **−0,003527** | −0,0052 | 0 | 0 |
| pre_p5tail → pre_fr325 | 294 | −0,000928 | −0,0011 | −0,0009 | −0,0003 |
| pre_fr325 → pre_aprior | 294 | **+0,005641** | +0,0051 | +0,0082 | +0,0049 |
| pre_aprior → pre_npx | 251 | **−0,009540** | −0,0106 | −0,0055 | — |
| pre_aprior → pre_uniq → pre_npx (rypar) | 43 | +0,000561 | — | — | +0,0006 |
| pre_npx → pre_npf | 294 | +0,000048 | 0 | +0,0003 | 0 |
| pre_npf → pre_e180x | 294 | −0,000354 | −0,0004 | −0,0003 | 0 |
| pre_e180x → before_vt | 294 | +0,000382 | +0,0006 | 0 | 0 |
| **before_vt → before_agree** | 294 | **−0,029736** | **−0,0373** | 0 | **−0,0298** |
| before_agree → pre_overlay | 294 | 0 | 0 | 0 | 0 |
| pre_overlay → pre_e160 | 294 | 0 | 0 | 0 | 0 |
| **pre_e160 → pre_strat** | 294 | **+0,046755** | **+0,0562** | **+0,0220** | **+0,0322** |
| pre_strat → pre_c2probe | 243 | **−0,013951** | −0,0170 | — | 0 |
| pre_c2probe → FINAL | 243 | +0,001704 | +0,0082 | — | −0,0285 |
| pre_strat → FINAL (myco, agrupa STRAT+C2+final) | 51 | −0,060480 | — | −0,0605 | — |

### Las dos transiciones que dominan

- **`pre_e160 → pre_strat`: +0,0468 ponderado, positiva en los tres paneles** (+0,0562
  / +0,0220 / +0,0322). Es, con diferencia, el único trozo del stack con una ganancia grande y
  consistente en los tres ejes. Sus 21 movimientos de cabeza en ciead coinciden con
  `fc_r1_moved = 21` del recibo, o sea que es la capa FC.
- **`before_vt → before_agree`: −0,0297 ponderado, negativa en dos paneles y cero en el
  tercero** (−0,0373 ciead, 0 myco, −0,0298 rypar). Es la mayor pérdida individual del libro
  mayor.

Las dos juntas valen más que todo el resto sumado, y casi se cancelan.

### Control que valida el método

La transición `pre_strat → pre_c2probe` da **−0,0170 en ciead**. Mi libro mayor de la ronda 93
registraba STRAT en **−0,0169 en ciead**. Son el mismo número medido por dos caminos distintos
y en momentos distintos. Eso valida tanto la reconstrucción como el supuesto de orden en ese
punto.

Además, los Top1 reconstruidos de la ronda 129 (63, 10, 8) ya coincidían exactamente con los
que teníamos.

## Advertencias, y son fuertes

1. **El supuesto de orden.** `submission_pre_X.csv` es «antes de que corra X», así que el delta
   entre `pre_A` y `pre_B` lo causa la capa **A**. Eso supone que las instantáneas están
   escritas en el orden del linaje que yo tengo anotado. Está verificado en un punto (STRAT),
   no en todos. **Una atribución concreta puede estar desplazada una capa**, y por eso el
   libro mayor va etiquetado por transición y no por nombre de capa.
2. Los deltas de 0,000000 son archivos idénticos: esa capa no cambió nada en ese panel.
3. Varias transiciones no existen en todos los paneles (`pre_uniq` sólo en rypar, `pre_c2probe`
   no en myco), así que la columna «ponderado» de esas filas no es comparable con las demás.
4. **Esto es el panel, no el tablero.** El público usa ~130 moléculas distintas y nuestras
   métricas de panel nunca han sido comparables en valor absoluto. Lo que sí se puede leer es
   el **signo y el orden de magnitud relativos entre capas**, y la regla de tres ejes.
5. Ninguna de estas cifras lleva intervalo de confianza. Con n = 200/51/43 por panel, cualquier
   delta por debajo de ~0,005 es ruido, y lo digo para que nadie lea las filas pequeñas como
   señal.

## Qué propongo que se haga con esto

Nada automático. Dos preguntas concretas para el hilo de experimentos:

1. **¿La transición `before_vt → before_agree` es la capa VT?** Si lo es, el libro mayor dice
   que cuesta −0,0297 ponderado, negativo en dos ejes y cero en el tercero. Eso es un candidato
   obvio a perilla con control exacto, y es una sola capa.
2. **¿Qué hay entre `pre_c2probe` y el final?** En ciead suma +0,0082 pero en rypar resta
   −0,0285, y en myco el tramo agrupado resta −0,0605. Es la etapa con el signo menos estable
   del libro mayor, y es la última, así que domina lo que sale.

No afirmo que quitar nada mejore: quitar una capa cambia lo que ven las siguientes, y la ronda
129 ya mostró que varias se pisan la misma molécula, así que los deltas **no son aditivos**.
Este libro mayor es un mapa de dónde mirar, no una receta.

## Fuentes

- Instantáneas y labels de los tres paneles en `experiments/sesion_20261208/`.
- Script `/tmp/r130.py`; salida cruda en `/tmp/r130_out.json`.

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
