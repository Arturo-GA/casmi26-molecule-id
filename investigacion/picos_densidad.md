# La densidad de picos: el test trae 230 y las bibliotecas no Enveda unos 20. Confirmado

Medido el 2026-12-13 con `exp102/picos_densidad.py` → `exp102/picos_densidad.log`, sobre
`exp92/np_input/comp/train.parquet` (2 538 424 espectros) y `exp92/np_input/comp/test.parquet`
(1213 espectros).

La afirmación externa era: test ≈230 picos de mediana, timsTOF del train ≈138, resto de bibliotecas
≈20. **Se confirma a la cifra, las tres.**

## Train, por biblioteca

| `ingest_lib` | mediana | media | n |
|---|---|---|---|
| **enveda-180** | **138** | 246,5 | 1 153 785 |
| pluskal_ms2 | 21 | 35,1 | 527 581 |
| riken | 9 | 36,7 | 347 171 |
| gnps | 46 | 218,5 | 220 849 |
| massbank | 11 | 26,0 | 101 727 |
| mona | 57 | 293,6 | 92 416 |
| spectraverse | 47 | 113,6 | 50 933 |
| msdial | 11 | 43,0 | 40 765 |
| drug_plus | 108 | 112,3 | 2 545 |
| masaryk | 9 | 11,1 | 652 |

**timsTOF del train: mediana 138. Todo lo que no es timsTOF: mediana 20.** Y los 1 153 785 espectros
timsTOF del train son **exactamente** los de `enveda-180`, sin una sola excepción: es la única
biblioteca del instrumento del test.

## Test

**Mediana 230 picos, media 330, máximo 3259. Los 1213 espectros son timsTOF.** Es decir el test es
**más denso incluso que el timsTOF del train** (230 contra 138), y **once veces más denso que las
bibliotecas no Enveda** (230 contra 20).

Y un dato que no estaba en la afirmación y que importa:

| aducto | mediana de picos | n |
|---|---|---|
| `[M+H]+` | 276 | 959 |
| `[M-H]-` | **60** | 193 |
| `[M+CH2O2-H]-` | **27** | 31 |
| `[M+Na]+` | 38 | 22 |
| `[M+NH4]+` | 216 | 4 |
| `[M+K]+` | 230 | 2 |
| `[M+Cl]-` | **30** | 2 |

positivo: mediana **270** · negativo: mediana **56**

**Los espectros negativos del test son cinco veces más pobres que los positivos**, además de no tener
simulador que los puntúe (`b4_negativos.md`). Las 29 moléculas ciegas del test acumulan las dos
desventajas a la vez, lo que explica por qué el techo del oráculo sobre ellas era modesto: no es solo
que no las puntuemos, es que traen poca información que puntuar.

## Por qué esto es un problema de medida, no de química

Una similitud simétrica —coseno o entropía— normaliza por la intensidad total de **las dos** partes.
Si la consulta trae 230 picos y la referencia 20, los ~210 picos de la consulta que no encuentran
pareja **cuentan como desacuerdo**, cuando en realidad solo significan que la referencia se midió en
otro aparato con menos sensibilidad. **La penalización crece con la calidad de nuestra consulta**, que
es justo al revés de lo que debería.

Eso predice un sesgo concreto y comprobable: el canal de biblioteca debería funcionar mucho peor
contra `massbank`, `riken`, `msdial` o `pluskal_ms2` (medianas de 9 a 21) que contra `enveda-180`
(138), y **no porque esas bibliotecas sean peores, sino porque son más pobres en picos**.

La vía para corregirlo es una **similitud de un lado**, que penaliza solo los picos de la referencia
que faltan en la consulta y no al contrario: es la búsqueda inversa de Xing y Dorrestein (2025). Su
forma más simple es un único parámetro:

```
sum_qry = sum_matched_qry + (sum_total_qry - sum_matched_qry) * (1 - penalty)
```

con `penalty = 0` reproduciendo exactamente lo actual y `penalty = 1` ignorando por completo los
picos de la consulta sin pareja. **Medición pendiente** (barrido en 0 / 0,3 / 0,6 / 1 sobre el canal
de biblioteca no Enveda, con el control de que `penalty = 0` reproduzca A al candidato).
