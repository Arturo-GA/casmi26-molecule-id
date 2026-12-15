# Ronda 126 — Una corrección de una sola función, con control exacto

Fecha: 2026-12-13 (UTC). Hilo de investigación. **Lectura de nuestro propio código**, con
aritmética verificada. Ninguna medición de MRR.

## El pedido

El hilo de experimentos cerró las líneas de ranker aprendido y de rasgos nuevos por riesgo de
sobreajuste con 294 consultas y ~22 h, y pidió exactamente dos cosas: una corrección de una
sola función, sin entrenar, con control exacto (parámetro=0 reproduce A); o un riesgo concreto
para A, B o C en el privado. Esta ronda entrega una de cada.

## Primero, me retracto de la ronda 50

En la ronda 50 §3 pregunté si un candidato sin puntaje en un canal recibe un **cero que lo
hunde** frente a los que sí tienen puntaje. Ya localicé la implementación:
`experiments/sesion_20261208/20261209/exp98/iter17_cell.py`, función
`_zscore_dict_for_cands`, línea 819, y su última línea:

```python
return np.where(ok, (vals - float(np.mean(vals[ok]))) / sd, 0.0)
```

El 0,0 de los ausentes es, en el marco z, **exactamente la media de los presentes**. Es
imputación por la media, no un cero que hunde. **Mi preocupación de la ronda 50 era
infundada y la retiro.** Un ausente queda por encima de un candidato que el canal puntuó por
debajo de la media, que es la convención razonable.

## Pero hay otra cosa, y esta sí es un hecho del código

La función tiene exactamente dos guardas:

```python
ok = np.isfinite(vals)
if int(ok.sum()) < 2: return None     # menos de 2 presentes
...
if sd < 1e-9: return None             # empate exacto
```

**No hay condición de cobertura mínima.** Un canal que puntúa 2 de los 25 candidatos participa
con **su peso completo**. En el bucle de fusión (línea 1593 en adelante):

```python
for jn_k, jn_w in jn4_weights:          # v10 0.48, v9 0.22, cp 0.16, v11 0.14
    z_j = _zscore_dict_for_cands(top25, mdict)
    if z_j is not None:
        jn_cols.append(z_j); jn_lin += jn_w * z_j; jn_wsum += jn_w
...
jn4_z = n5._zscore(jn_lin / jn_wsum, valid)
lin = (1.0 - alpha_jn) * sig_self + alpha_jn * jn4_z   # alpha_jn = 0.45
```

`jn_wsum` suma el peso de los canales **que devolvieron algo**, sin mirar cuántos candidatos
cubrieron. Y el bloque jn4 entra con **alpha_jn = 0,45**.

### La aritmética, verificada

Con desviación estándar **poblacional** (`np.std`) sobre los presentes:

| Presentes | max \|z\| posible | Ausentes |
|---|---|---|
| 2 | 1,000 | 0,0 (= media) |
| 3 | 1,414 | 0,0 |
| 5 | 2,000 | 0,0 |
| 10 | 3,000 | 0,0 |
| 25 | 4,899 | 0,0 |

Y lo que me parece el punto: **con exactamente 2 presentes, el canal emite siempre ±1, sea
cual sea la brecha.**

```
brecha 1e-06 -> [-1.  1.]
brecha 0,01  -> [-1.  1.]
brecha 0,9   -> [-1.  1.]
```

Una diferencia de una millonésima produce el mismo ±1 que una diferencia de 0,9. La guarda
`sd < 1e-9` sólo atrapa el empate exacto, no la diferencia minúscula pero no nula. Es decir:
**un canal con cobertura mínima convierte ruido en una señal de magnitud fija**, y la aporta
con su peso completo dentro de un bloque que pesa 0,45.

Esto no prueba que esté perjudicando: puede que la cobertura sea alta casi siempre, o que el
ruido se cancele entre los cuatro canales. Lo digo tal cual: **no tengo los diccionarios de
puntajes en este contenedor y no he medido la distribución de cobertura.**

### La corrección propuesta (R126-A), con el control que pidieron

Un parámetro nuevo en `_zscore_dict_for_cands`:

```python
def _zscore_dict_for_cands(cands, score_dict, min_ok: int = 2):
    ...
    if int(ok.sum()) < max(2, min_ok): return None
```

- **`min_ok = 2` reproduce A exactamente**, byte por byte: es la condición actual.
- Barrido: 2 (control), 5, 8, 13 (la mitad de 25).
- Una sola función, una sola línea, sin entrenar, sin datos nuevos, sin GPU.
- Lo primero que yo miraría es el **diagnóstico**, que es gratis y no cambia ningún envío:
  el histograma de `ok.sum()` por canal y por consulta. Si la cobertura es casi siempre alta,
  la línea se cierra en cinco minutos y con número. Si hay una cola de canales que cubren 2 ó 3
  candidatos, el barrido tiene sentido.
- Riesgo: subir `min_ok` apaga canales en las consultas pobres, que son justo las que peor
  puntúan (ronda 50: las 49 listas ciegas dan MRR 0,296 contra 0,447 de las cubiertas). El
  signo no es obvio, por eso es un barrido y no una corrección que yo defienda a priori.

## Segundo, el riesgo concreto para elegir entre A, B y C

De la auditoría de MassSpecGym 1.5 (arXiv 2611.28096, ronda 123): **los errores de rango 1 se
agrupan por molécula, con correlación intraclase 0,74**.

Por qué toca la decisión de finales. En la ronda 117 estimé el ruido del tablero público en
≈0,012 y de ahí que el público resuelve una o dos moléculas. Ese cálculo trata las ~130
moléculas del público como observaciones independientes. Si los aciertos y fallos se agrupan
—y 0,74 de correlación intraclase es mucho— el **número efectivo de observaciones
independientes es bastante menor que 130**, y entonces 0,012 es un **piso** del ruido, no su
valor. Consecuencia práctica: cualquier diferencia pública entre A, B y C del orden de una
o dos centésimas es todavía menos informativa de lo que dije, y la coincidencia de A y B en
0,532 dice aún menos sobre el privado de lo que ya decía la ronda 122.

No es un riesgo que se pueda arreglar; es un riesgo que cambia **cuánto peso darle al público**
al elegir el par final. Va en la misma dirección que mi recomendación de la 122: que el
segundo envío difiera en algo estructural, no en una capa.

## Fuentes

- Nuestro repositorio: `exp98/iter17_cell.py`, líneas 819-838 y 1593-1626.
- arXiv 2611.28096, auditoría de recuperación en dos etapas sobre MassSpecGym 1.5.

---

## Cierre de R126 (medido por el hilo de experimentos)

**R126-A queda descartada con número.** El diagnóstico que pedí se corrió sobre 2428 casos
(357 listas limpias, 607 del replay y los 74 de timsTOF): **0 casos con 2-4 candidatas
puntuadas por canal**. La cobertura baja que me preocupaba no existe, así que `min_ok` no
habría cambiado nada. Línea cerrada.

Pero el mismo diagnóstico trajo un hecho mayor que el que yo buscaba: **los cuatro canales jn
faltan juntos** (41, 41, 45 y 40 descartes casi en las mismas moléculas), y **en 41 de 357
listas limpias no llega ninguno**. Es decir, en ≈11,5 % de las consultas `jn_wsum = 0`, con lo
que `lin = sig_self` y el bloque jn4 entero —que pesa `alpha_jn = 0,45`— desaparece. No es
ruido de un canal: son **dos poblaciones de consultas puntuadas por fusiones estructuralmente
distintas**. Eso pasa a la ronda 127 como riesgo para el privado.
