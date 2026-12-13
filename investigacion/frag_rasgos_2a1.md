# ¿Están guardados los cuatro rasgos de fragmentos por candidata? ¿Y qué módulo corre en A y B?

Medido el 2026-12-13, solo lectura, sin GPU.

## 1. Los rasgos existen, pero **no están guardados por candidata**

`baseline/kaggle_v1/source_decoded/frozen_0465/engine2_casmi_engine.py`, línea **404**, los calcula
los cuatro de golpe:

```python
r["frag"] = F1.max(1); r["frag_ad"] = F2.max(1); r["frag_mean"] = F3.mean(1); r["frag_pol"] = F3.max(1)
```

donde `F1` es `pv.explain_score` por pico, `F2` es `explain_score_adduct` con el aducto de cada pico,
y `F3` es `explain_score` con el modo de cada pico. Es decir: **`frag` y `frag_pol` son máximos sobre
los picos, `frag_mean` es una media, y `frag_ad` es el único que mira el aducto.**

Pero viven en el diccionario `r` del motor, en memoria, y **no llegan a ningún fichero**.
`exp100/out/w_base/frozen_candidate_evidence.parquet` tiene 15 117 filas y **13 columnas**, y ninguna
es de fragmentos:

```
molecule_id, smiles, metric_key, baseline_rank, processed, library_max,
proxy_gl, ice, gl, main_rank, prefusion_rank, engine2_rank, pubchem_rank
```

**Consecuencia directa: el conteo que se pedía —en cuántas de las consultas limpias con la verdad en
el puesto 2-3 y misma fórmula que la cabeza cada rasgo pondría la verdad por encima— no se puede
hacer con lo que hay en disco.** Haría falta volver a correr el motor sobre esas consultas guardando
los cuatro rasgos, lo que significa un replay nuevo, no una lectura. No lo he hecho ni lo he
estimado: queda planteado como lo que es, un experimento, no una consulta.

## 2. Qué módulo de fragmentos corre de verdad en A y en B

**El mismo, y es `frag_rescore.py`.** Está empaquetado como carga base64+lzma dentro de la **celda de
código 30** de `casmi26-0532-iter17-frnet-exp19tail.ipynb` (A), junto a `analog_core.py` y con su
sha256 declarado en el propio código. La celda 30 de `casmi26-0532-cartera-c.ipynb` (C) lleva la misma
carga.

Para B no hace falta comprobarlo aparte: B es A con **un único cambio, `STRAT_ON` en la celda 37**
(verificado byte a byte en `exp102/ver_bprime.py`), así que su celda 30 es la de A. **Los tres corren
el mismo módulo de fragmentos.**

Lo que sí cambia entre ellos es lo que viene **después**: C añade dos celdas (42 y 43) y una de ellas
es un postprocesador de fragmentos entre isómeros de igual fórmula. Ese sí es código nuevo, y es la
**única** diferencia entre C y B′ (ver `vt_capa.md` y los informes de B′).

## 3. Lo que esto cierra y lo que deja abierto

- **Cerrado:** no hay que buscar más un módulo de fragmentos distinto entre A y B. Es el mismo fichero
  empaquetado, con el mismo hash declarado.
- **Abierto, y sin medir:** si alguno de los cuatro rasgos discrimina en los casos 2→1. Para
  responderlo hay que persistir los rasgos en un replay, y eso cuesta una corrida completa. Dado lo
  que dice `c72_clases_vt.md` —que la columna «fuera» es idéntica en A, B y C, o sea que nadie mete
  verdades nuevas en el top 25—, un rasgo que solo reordena dentro del top 25 tiene el mismo techo
  que todo lo demás que hemos probado: las 275 de 357 que ya están dentro.
