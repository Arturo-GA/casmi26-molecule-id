# Exp81. Exp74 seguido de un intercambio RRC2

El intercambio añadido a Exp74 cambió 140 listas. En las 288 consultas con ambos rankings válidos, el ΔMRR@25 fue **+0,002257 frente a Exp74** (IC 95 % por molécula [−0,000694, +0,005498]) y **+0,003973 frente a Exp64** (IC [−0,000519, +0,008534]). Frente a RRC2 solo, la combinación obtuvo +0,002121 (IC [−0,000438, +0,005266]). Se conservaron el primer puesto y el universo de cada lista. [Protocolo fijado](PROTOCOL.md) · [Sello ciego](freeze.json) · [Resultados](results.json)

| Fuente | Rankings válidos / consultas | Exp74 ΔMRR vs base | RRC2 solo ΔMRR vs base | Combinado ΔMRR vs base | Ascensos / descensos vs base | Incremento vs Exp74 | Ascensos / descensos vs Exp74 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Rypar | 38/43 | +0,004386 | +0,008772 | +0,015351 | 4 / 0 | +0,010965 | 3 / 0 |
| CIeaD | 199/200 | −0,001274 | −0,001089 | −0,001190 | 10 / 13 | +0,000084 | 6 / 6 |
| Myco | 51/51 | +0,011393 | +0,008170 | +0,015641 | 13 / 2 | +0,004248 | 3 / 0 |
| Tres replays | 288/294 | +0,001716 | +0,001852 | +0,003973 | 27 / 15 | +0,002257 | 12 / 6 |

Heimiomycin A en Myco fue la única identidad que subió frente a ambos brazos por separado. Estaba en el puesto 7 en la base y con RRC2 solo, en el 5 con Exp74 y en el 4 con la combinación. La mayor estimación incremental procede de Rypar y no se tradujo en nuevos aciertos de top 1 ni top 25. [Rangos por consulta](paired.csv)

En las 230 consultas con donante válido para ambos modelos, el incremento de la combinación sobre Exp74 fue +0,002101 con picos reales y +0,001232 con picos donantes. Real menos donante en la combinación fue +0,004972, con IC [+0,000036, +0,010699]. Solo 111 consultas usaron exactamente los mismos espectros de origen en ambas corridas donantes. En ellas, real menos donante fue +0,007743, con IC [−0,000979, +0,017536]. Los dos métodos eligen y procesan los picos de forma distinta. [Decisiones y procedencia del donante](blind.json) · [Contrastes pareados](results.json)

Exp74 conserva las listas ordenadas de peso 0,75 y Exp79 conserva los rangos RRC2 por consulta. Las listas de partida coincidieron en los 294 replays. En MFSA coincidieron los 40 identificadores, pero ninguna lista base completa. Exp74 usó Full1 con la ventana íntegra de PubChem y pool, mientras Exp79 usó Full1 con pool principal. MFSA queda fuera de las métricas de combinación. [Cobertura](results.json)
