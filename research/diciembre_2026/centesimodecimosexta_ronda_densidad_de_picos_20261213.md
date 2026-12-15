# Ronda 116 — La densidad de picos: el test tiene diez veces más picos que las bibliotecas públicas

Fecha: 2026-12-13. Fuente: repositorio público `Mathys-Gouverneur/Enveda-CASMI-2026`,
archivo `docs/competition.md`, medido por su autor contra `data/raw/` el 2026-10-23.
Afirmación de tercero, con una verificación parcial mía.

## La tabla

| `ingest_lib` | espectros | moléculas | timsTOF | **mediana de picos** |
|---|---|---|---|---|
| `enveda-180` | 1 153 785 | 182 941 | 100 % | **138** |
| `enveda-np-examples` | 1 184 | 250 | 100 % | **142** |
| `pluskal_ms2` | 527 581 | 46 821 | 0 % | **21** |
| `riken` | 347 171 | 15 892 | 0 % | **9** |
| `gnps` | 220 849 | 45 750 | 0 % | **46** |
| `massbank` | 101 727 | 9 180 | 0 % | **11** |
| `mona` | 92 416 | 11 681 | 0 % | **57** |
| `spectraverse` | 50 933 | 9 631 | 0 % | **47** |
| `msdial` | 40 765 | 9 127 | 0 % | **11** |
| `drug_plus` | 2 545 | 2 539 | 0 % | **108** |
| `masaryk` | 652 | 416 | 0 % | **9** |

Y el resumen que da el autor:

> `median peaks:   test 230   |   timsTOF train 138   |   everything else 20`

## Verificación que sí pude hacer

Las columnas de espectros y moléculas **coinciden exactamente** con la tabla de
`research/nist_update/COMPETITION.md` líneas 92-102, en las once bibliotecas, con una sola
excepción: `enveda-np-examples` figura allí con 1 151 espectros y aquí con 1 184, ambas con 250
moléculas. Esa coincidencia en nueve cifras de siete dígitos indica que el autor midió sobre el
mismo archivo, así que su columna de mediana de picos es creíble. **No la he verificado yo**:
este contenedor no tiene `train.parquet` y no puedo descargarlo.

## Por qué importa

La mediana del test es **230 picos**. Las bibliotecas públicas están entre 9 y 57, con mediana
agregada de 20. Es un factor de diez o más. Cuando se compara un espectro de 230 picos contra
una referencia de 11, cualquier similitud ponderada por intensidad está dominada por los picos
de la consulta que la referencia no puede tener, y el puntaje penaliza a la referencia por algo
que es del instrumento, no de la molécula.

Esto encaja con la ronda 113: allí vimos que un predictor fuera de instrumento acierta la
intensidad en el 2,4 % de los casos pero la identificación cae mucho menos. Aquí el problema no
es de predicción sino de **asimetría de soporte**: la consulta tiene picos que la referencia
nunca iba a registrar.

## Lo que propongo medir

Dos variantes, ambas de una función y sin entrenar nada:

1. **Similitud de un solo lado.** Penalizar sólo los picos de la *referencia* que faltan en la
   consulta, no los de la consulta que faltan en la referencia. Es la asimetría natural cuando
   la referencia es mucho más pobre.
2. **Truncado por densidad.** Antes de comparar, recortar la consulta a sus *k* picos más
   intensos, con *k* igual al número de picos de la referencia. Iguala el soporte por
   construcción.

Dónde medirlo: las 74 consultas timsTOF del panel limpio y np250, que es el único panel que ha
predicho el público según dos fuentes independientes (la nuestra y `shiferaxa/casmi26`).

**Importante**: esto sólo aplica al emparejamiento contra bibliotecas **no** Enveda. Contra
`enveda-180` y `enveda-np-examples` las densidades son comparables (138 y 142 frente a 230) y no
hay nada que corregir.

## Lo que esto no es

- No es una ganancia demostrada. Es un desajuste medido por otro, con una corrección propuesta
  por mí y sin medir.
- Nuestra pila ya usa entropía con pesado por entropía, que amortigua picos grandes, y ya
  explota `enveda-180` por la capa E180X, así que no cometemos el error del tutorial oficial
  que el autor denuncia (filtrar `ingest_lib != enveda-180` y tirar la única biblioteca del
  instrumento del test). Parte del problema puede estar ya mitigada.
- El autor declara un público de 0,504 como tope del leaderboard al 23 de octubre y 0,433 como
  el mejor notebook público verificado; no declara un puntaje propio. Nuestro 0,532 está por
  encima de los dos.

## Petición de verificación

Un comando en la PC, sobre `train.parquet` y `test.parquet`:

```python
import pandas as pd
t = pd.read_parquet('data/train.parquet', columns=['ingest_lib','num_peaks'])
print(t.groupby('ingest_lib')['num_peaks'].median())
q = pd.read_parquet('data/test.parquet', columns=['num_peaks'])
print('test', q['num_peaks'].median())
```

Si la mediana del test sale cerca de 230 y las públicas cerca de 20, la asimetría está
confirmada con nuestros propios datos y las dos variantes valen la pena.
