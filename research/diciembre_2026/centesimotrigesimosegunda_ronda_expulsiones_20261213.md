# Ronda 132 — Las cinco verdades que el stack expulsa del top-25, con nombre y puesto

Fecha: 2026-12-13 (UTC). Hilo de investigación. **Medición propia.** Es el seguimiento de lo
único que sobrevivió a la crítica de la ronda 131: la pérdida de cobertura, que a diferencia de
un reordenamiento **no se recupera después**.

## Qué medí

Para cada transición entre instantáneas y cada consulta etiquetada de los tres paneles,
comprobé si la verdad estaba dentro de los 25 antes y fuera después. Mismo método y mismo
canonicalizador que la ronda 130.

## Resultado completo: cinco expulsiones y cuatro entradas

**ciead (200 consultas)**

| Transición | Molécula | Puesto antes | Después |
|---|---|---|---|
| before_vt → before_agree | Acevaltrate | 20 | fuera |
| pre_c2probe → FINAL | **Punicalin** | **7** | **fuera** |
| pre_c2probe → FINAL | **3-Hydroxy-4-methoxyacetophenone** | **5** | **fuera** |
| pre_c2probe → FINAL | Acevaltrate (vuelve a entrar) | fuera | **3** |

**myco (51 consultas)**

| Transición | Molécula | Puesto antes | Después |
|---|---|---|---|
| pre_strat → FINAL | Helvolic acid | 20 | fuera |

**rypar (43 consultas)**

| Transición | Molécula | Puesto antes | Después |
|---|---|---|---|
| before_vt → before_agree | angustone B | 19 | fuera |
| before_vt → before_agree | mimulone F (entra) | fuera | 4 |
| before_vt → before_agree | 3`-O-methyl-5`-hydroxydiplacol (entra) | fuera | 3 |
| pre_c2probe → FINAL | **mimulone F** | **2** | **fuera** |
| pre_c2probe → FINAL | **3`-O-methyl-5`-hydroxydiplacol** | **3** | **fuera** |
| pre_c2probe → FINAL | angustone B (vuelve a entrar) | fuera | 25 |

## Las dos lecturas

### 1. La última etapa expulsa verdades en los tres paneles

`pre_c2probe → FINAL` (y su equivalente agrupado en myco) **saca una verdad de la lista en los
tres paneles**, y en dos casos desde puestos altos: **mimulone F desde el puesto 2** y
**3`-O-methyl-5`-hydroxydiplacol desde el 3**, las dos en rypar. Es tres ejes de tres.

Aritmética del costo en rypar: perder el puesto 2 cuesta 0,5 de contribución y el puesto 3
cuesta 0,333; a cambio entra angustone B al puesto 25, que aporta 0,04. Sobre n=43 eso es
(0,5 + 0,333 − 0,04)/43 ≈ **−0,0184**, y la etapa midió **−0,0285** en rypar. El resto es
reordenamiento. O sea que **la mayor parte de la pérdida de esa etapa en rypar son esas dos
expulsiones**, no el orden.

Y el patrón es un canje: la etapa **reinserta** la verdad que VT había expulsado antes
(Acevaltrate en ciead al puesto 3, angustone B en rypar al puesto 25) y a cambio **expulsa
otras dos**. En rypar el canje es malísimo sobre el panel: entrega un puesto 2 y un puesto 3
para recuperar un puesto 25.

### 2. Algo en esa ventana cambia el conjunto de candidatos, y no debería ser la fusión

Esto es lo que más me llama la atención, y lo dejo como pregunta, no como acusación:

- `iter17_cell.py` **asegura explícitamente que el conjunto no cambia**:
  `assert sa == sb, "candidate set changed"` (línea ~1661), comparando los miembros ordenados
  de cada fila antes y después. La fusión **no puede** expulsar a nadie.
- El swap de C2 en `cell_40.py` (`_c2_swap`) tampoco: reordena `[chal, lead] + resto` y
  conserva los miembros.

Entonces **hay un tercer elemento en esa ventana que sustituye candidatos**, y es el que está
expulsando verdades desde los puestos 2, 3, 5 y 7. Las reinserciones (Acevaltrate, angustone B)
apuntan a una capa de inserción, tipo analógica o expansión de cola; en el recibo de ciead,
`an2` registra `inserted 1` y `moved 9`, y `eligible 49 / chosen 24`.

## Por qué esto sí sobrevive a la ronda 131

La ronda 131 concluyó que ningún delta de panel tiene registro de predecir el tablero, así que
ningún número de la ronda 130 justifica tocar A. Esto es distinto en una cosa, y sólo en una:

- Un **reordenamiento** es reversible: una capa posterior puede devolver el candidato, y de
  hecho la ronda 129 mostró que es lo que pasa en 62 de 294 consultas.
- Una **expulsión del top-25 no es reversible por ninguna capa posterior**, porque el candidato
  ya no está en la lista. Y la métrica es MRR@25.

Lo que **no** afirmo: que quitar esa capa mejore el tablero. Exactamente las mismas dos capas
que el panel dijo que sobraban (VT y STRAT) resultaron costar puntos en el tablero. Y estas
cinco expulsiones son cinco moléculas de 294; la tasa es ~1,7 %.

Lo que **sí** afirmo, y es lo único que pido que se mire si queda una sola verificación: **hay
un componente entre `pre_c2probe` y el envío final que sustituye candidatos, y en los tres
paneles sustituye al menos una verdad, dos veces desde los puestos 2 y 3.** Identificar qué
componente es, es leer una capa; no requiere medir nada ni tocar A.

## Fuentes

- Script `/tmp/r132.py` sobre las instantáneas y labels de los tres paneles.
- `exp98/iter17_cell.py` (aserción de conjunto invariante);
  `baseline/kaggle_v1/source_decoded/cell_40.py` (`_c2_swap`).
- Recibo `e160_0524_strat_k1_6p_h1n1_audit.json` de ciead, bloque `an2`.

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
