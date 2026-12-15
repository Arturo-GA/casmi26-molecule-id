# Ronda 69 — El instrumento como la variable que ignoramos

Fecha: 2026-12-12. **Dato** = verificado con fuente; **inferencia** = mía.

## El dato que cambia la prioridad

**Dato (del hilo de experimentos, hoy).** El test es **100 % timsTOF**, y de nuestras 357
listas limpias **solo 74 son de ese instrumento** (myco y mycoext). En esas 74, **B gana a A
por +0.033**, el triple de su ventaja global, y C empata con B.

**Inferencia.** Entonces la mayor parte de nuestro panel mide un dominio que el test no tiene, y
la decisión final se está tomando, en los hechos, con 74 listas. Antes de buscar un canal nuevo,
hay que ver si podemos **ampliar el panel dentro del dominio correcto**. Eso vale más que
cualquier señal nueva a esta hora.

## Lo que ya tenemos y no estamos usando

**Dato (nuestro `COMPETITION.md`).** `train.parquet` y `test.parquet` **traen una columna
`instrument_type`**, y train trae además `ingest_lib` con la biblioteca de origen:

| `ingest_lib` | Espectros | Estructuras | Nota del propio documento |
|---|---|---|---|
| **enveda-180** | 1 153 785 | 182 941 | **mismo timsTOF que el test**, pero química sintética tipo fármaco |
| pluskal_ms2 (MSnLib) | 527 581 | 46 821 | Orbitrap, protocolo consistente |
| **riken** | 347 171 | 15 892 | **metabolitos especializados de plantas** |
| gnps | 220 849 | 45 750 | la mayor colección pública de productos naturales, heterogénea |
| massbank | 101 727 | 9 180 | consorcio curado |
| mona | 92 416 | 11 681 | MassBank of North America |
| spectraverse | 50 933 | 9 631 | agregación armonizada |
| msdial | 40 765 | 9 127 | colecciones de MS-DIAL |

**Dos consecuencias que no habíamos juntado.**

1. **Enveda-180 ya está dentro de train.** No hay que descargar nada de Zenodo: es la mayor
   fuente de train y es **el mismo instrumento que el test**. Su debilidad es química (fármacos
   sintéticos), no instrumental.
2. **La combinación que de verdad queremos** —producto natural **y** timsTOF— es una pregunta
   que se responde con un `groupby` de dos columnas y que nadie ha hecho.

## Propuesta I69 (censo local, sin descargas, sin pesos, fuera del pipeline)

1. **Censo A (minutos).** `groupby(ingest_lib, instrument_type)` sobre train: cuántos espectros
   y cuántas estructuras hay por par. En particular, cuántas estructuras de **riken, gnps,
   massbank, mona** están medidas en el **mismo `instrument_type` que el test**.
2. **Si ese cruce existe: panel nuevo del dominio correcto.** Construir listas de validación con
   esas estructuras, disjuntas por esqueleto de las 74 actuales, y medir A y B ahí. Pasaríamos
   de decidir con 74 listas a decidir con 74 + N, **en el instrumento del test y en química de
   producto natural**. Esto no es un canal: es mejorar el instrumento de medición con el que se
   elige la pareja final, que hoy es la decisión de mayor valor.
3. **Si el cruce está vacío**, queda establecido —con número— que **ningún panel puede ser a la
   vez del instrumento y de la química del test**, y que las 74 son lo mejor disponible. Es un
   dato que conviene tener escrito antes de elegir.
4. **Censo B, complementario (también barato).** Para las 74 listas timsTOF, ver de qué
   `instrument_type` provienen las coincidencias que hoy alimentan el canal de analogía. Si ya
   son casi todas del mismo instrumento, no hay nada que ganar por ahí; si son de otro,
   entonces una **segunda columna de analogía calculada solo contra filas del mismo
   instrumento** es una variante medible, fusionada con la convención Iter17 y una sola λ
   elegida en una mitad y leída en la otra.

**Criterio para el punto 4:** ΔMRR con IC95 > 0 en la mitad no usada, dentro de las 74.
**Costo:** dos `groupby` sobre un parquet local y, si procede, cosenos contra un subconjunto.
Nada de GPU, nada de red, nada que toque el pipeline sellado.

**Límite declarado.** Ampliar el panel **no** mejora el envío por sí mismo: mejora la
confiabilidad de la elección. Dado lo que calculé en la ronda 68 —el público no puede resolver
A frente a B—, el panel es el único instrumento de decisión que tenemos, y hoy mide en el
dominio equivocado el 79 % del tiempo.

## Fuentes

- `research/nist_update/COMPETITION.md` de nuestro repo (tabla de `ingest_lib`, columnas de
  train y test, descripción del test).
- Dato de Enveda-180 como timsTOF: nuestro `PAPERS.md` (1 158 293 espectros, 184 330 moléculas,
  CCS, release en Zenodo 21346580, CC BY 4.0, permitido por el anfitrión) y el propio título del
  release público.
