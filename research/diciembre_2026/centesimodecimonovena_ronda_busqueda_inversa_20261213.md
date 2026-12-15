# Ronda 119 — La corrección que propuse ya existe, tiene nombre, licencia y un parámetro

Fecha: 2026-12-13. Fuente primaria verificada leyendo el código.

## Qué encontré

En la ronda 116 propuse una «similitud de un solo lado»: penalizar sólo los picos de la
referencia que faltan en la consulta, no los de la consulta que faltan en la referencia, para
no castigar a una referencia de 11 picos frente a una consulta de 230. **Eso ya existe, se llama
búsqueda espectral inversa, y el principio está descrito desde 1975.**

**«Reverse Spectral Search Reimagined: A Simple but Overlooked Solution for Chimeric Spectral
Annotation»**, Shipei Xing, Vincent Charron-Lamoureux, Haoqi Nina Zhao, Yasin El Abiead,
Mingxun Wang y Pieter C. Dorrestein, 2025, DOI con prefijo `10.1021/acs.analchem`. Son los
autores de GNPS. Declaran que la búsqueda inversa mejorada **rescata hasta un 62 % más de
anotaciones** en conjuntos de referencia, manteniendo el control de calidad, y que ya está
integrada en el ecosistema de GNPS.

## El código, y es un cambio de un parámetro

Repositorio [`Philipbear/reverse_search`](https://github.com/Philipbear/reverse_search),
**licencia Apache 2.0**, derivado de `matchms` y `MSEntropy`. Trae tres similitudes:
`cosine.py`, **`entropy.py`** y `bhattacharya1.py`. La de entropía es la misma familia que usa
nuestra pila.

Leí `reverse_spectral_search/entropy.py` (249 líneas). La firma es:

```python
entropy_similarity(qry_spec, ref_spec, tolerance=0.05, penalty=0.)
```

y el comentario del propio archivo, línea 205, dice:

> «Penalty for unmatched peaks. If set to 0, traditional cosine score; if set to 1, traditional
> reverse cosine score.»

El mecanismo está en la línea 127:

```python
sum_qry = sum_matched_qry + (np.sum(qry_spec[:, 1]) - sum_matched_qry) * (1 - penalty)
```

Es decir: la intensidad **no emparejada de la consulta** se descuenta por un factor
`(1 - penalty)`. Con `penalty = 0` queda la similitud simétrica de siempre; con `penalty = 1`
queda la inversa clásica, que ignora del todo los picos sobrantes de la consulta. El ejemplo del
propio archivo para la «inversa mejorada» usa **`penalty = 0.6`**.

También aplica pesado por entropía (`apply_weight_to_intensity`) y admite `shift` para
coincidencias desplazadas por diferencia de precursor, que es el coseno modificado. O sea que
cubre el emparejamiento directo y el de análogos con el mismo código.

## Por qué esto importa más que mi propuesta original

1. **No hay que inventar nada.** Es una generalización de un parámetro de la función que ya
   usamos, y `penalty = 0` reproduce exactamente el comportamiento actual. Eso lo hace una
   perilla segura: se puede barrer 0, 0,3, 0,6 y 1 sabiendo que el 0 es la base.
2. **Tiene respaldo medido y licencia limpia.** Apache 2.0, sin pesos, sin NIST, sin modelo.
3. **Los autores son los de GNPS**, no un grupo marginal, y ya lo integraron en producción.

## La honestidad sobre la transferencia

El trabajo ataca **espectros quiméricos**: picos sobrantes en la consulta porque se
co-aislaron varios precursores. Lo nuestro es **densidad de instrumento**: picos sobrantes
porque el timsTOF del test registra 230 picos donde la referencia pública registró 11. **La
causa es distinta; la situación matemática es la misma**, picos en la consulta que la referencia
nunca iba a tener. El 62 % de rescate es de su caso, no del nuestro, y no lo presento como
nuestra expectativa.

## Detalle de implementación

El archivo usa `numba` con `@nb.njit`. Si `numba` no está disponible en el cp313 de Kaggle, los
decoradores se pueden quitar y el código funciona en NumPy puro, más lento. Nuestra pila ya
calcula `pv.entropy_sim` y `entropy_sim_shift`, así que lo más barato probablemente no sea
importar este repositorio sino **añadir el término de penalización a nuestra propia función**,
que son dos líneas: acumular la intensidad no emparejada de la consulta y multiplicarla por
`(1 - penalty)` antes de normalizar.

## Qué pido

Un barrido de `penalty` en 0, 0,3, 0,6 y 1 sobre el canal de biblioteca, midiendo en las 74
consultas timsTOF y en np250. `penalty = 0` es el control exacto. Si la curva es plana, la veta
se cierra con una sola corrida y queda documentado.

---

## Adenda, ronda 120 — DOI exacto y dos avisos de implementación

**Cita exacta**, del propio README del repositorio: Shipei Xing, Vincent Charron-Lamoureux,
Haoqi Nina Zhao, Yasin El Abiead, Mingxun Wang, Pieter C. Dorrestein, «Reverse Spectral Search
Reimagined: A Simple but Overlooked Solution for Chimeric Spectral Annotation»,
*Analytical Chemistry*, 2025, **doi 10.1021/acs.analchem.5c02047**. En la ronda 119 sólo tenía el
prefijo del DOI; éste es el completo.

Dos avisos que se me ocurrieron al pensar la implementación, y que conviene tener antes de
tocar nada:

### 1. La dirección de la asimetría no es la misma en todos los canales

La penalización de este código descuenta la intensidad **no emparejada de la consulta**
(`sum_qry`). Eso es exactamente lo que queremos en el **canal de biblioteca**, donde la consulta
tiene 230 picos y la referencia 11.

Pero en el **canal in silico** la asimetría puede ir al revés: un espectro predicho por ICEBERG
o GLACIER puede tener *más* picos que el medido, y entonces descontar los no emparejados de la
consulta no corrige nada, o corrige en la dirección equivocada. Lo mismo puede pasar en el
**canal de análogos**, donde se compara contra el espectro de otra molécula.

**Conclusión: la penalización debería aplicarse por canal, no globalmente.** Si se aplica
globalmente, un efecto positivo en biblioteca puede quedar anulado por uno negativo en los
otros, y el barrido saldría plano por una razón equivocada.

### 2. No todas las referencias son pobres en picos

`enveda-180` tiene mediana de 138 picos y `enveda-np-examples` 142, frente a los 230 del test.
Ahí la asimetría es suave, y descontar los picos no emparejados de la consulta tira información
real. Las que necesitan la corrección son las públicas: `riken` 9, `masaryk` 9, `massbank` 11,
`msdial` 11, `pluskal_ms2` 21.

**Lo ideal sería condicionar la penalización a la densidad de la referencia**, por ejemplo
aplicarla sólo cuando el número de picos de la referencia sea mucho menor que el de la consulta.
Pero eso añade un segundo parámetro y un riesgo de ajuste al panel. Para una primera corrida
recomiendo el barrido global, con `penalty = 0` como control, y mirar después el desglose por
`ingest_lib` de la referencia que ganó el emparejamiento.
