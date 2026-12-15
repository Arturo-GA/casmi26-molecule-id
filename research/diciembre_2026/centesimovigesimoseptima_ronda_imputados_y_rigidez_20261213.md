# Ronda 127 — 992 candidatos imputados, y dónde la fusión tiene permiso para moverse

Fecha: 2026-12-13 (UTC). Hilo de investigación. **Datos de nuestros propios recibos** y
aritmética verificada. Ninguna medición de MRR nueva.

## 1. `n_virt_imputed`: un número que estaba en los recibos y no habíamos leído

En `e160_0524_strat_k1_6p_h1n1_audit.json` de los tres paneles:

| Panel | Consultas | `n_virt_imputed` | Por consulta |
|---|---|---|---|
| ciead | 200 | **992** | 4,96 |
| rypar | 43 | **336** | 7,81 |
| myco | 51 | **0** | 0,00 |

En los mismos recibos, la presencia de canal es prácticamente total: `n_v10_scored`,
`n_v9_scored`, `n_cp_scored` y `n_v11_scored` dan 200/200/200/200 en ciead y 51 de 51 en myco;
en rypar `n_cp_scored` = 38 de 43 (y `n_ice_scored` = `n_gl_scored` = 38).

Y el log de ciead muestra la etapa que los produce: `[vt] virtual tier 200/200 1743s`.

### Qué significa y qué no

**Dato:** cerca de **cinco candidatos por consulta en ciead y casi ocho en rypar llevan un
puntaje imputado, no medido**, dentro del top-25 que la fusión luego reordena. En myco, cero.

**No sé** qué valor se imputa: el código que define `n_virt_imputed` no está en este
contenedor (no aparece en ningún `.py` del repo; el número sale del kernel generado). Así que
no afirmo que la imputación sea la media, ni que esté mal.

**Lo que sí se sigue, y es un riesgo concreto para A:**

1. La proporción de imputados **depende del panel**: 0 en myco, 4,96 por consulta en ciead,
   7,81 en rypar. Cualquier lectura de la capa VT basada en paneles está confundida con eso.
   Un delta de VT medido en myco no dice nada sobre ciead y viceversa.
2. Explica mecánicamente la discrepancia de mi ronda 109. Allí conté la unión de las listas de
   motores guardadas contra `physical_candidates_by_query` y me salió **menos**, con moda
   **−4/−5 en 107 de las 200 consultas de ciead**. 992/200 = **4,96**. La coincidencia es
   demasiado buena para ser casual: los ~5 que me faltaban son, muy probablemente, los
   imputados, que existen como candidatos físicos pero no aparecen en los *snapshots* de
   puntajes. Eso cierra con mecanismo la retractación que ya hice en la ronda 109.
3. Encaja con la ronda 99: de las 28 cabezas forasteras, 26 ya estaban antes de que VT
   corriera y 28 de 28 antes de P5. Si los candidatos de VT entran con puntaje imputado,
   difícilmente pueden ganar la cabeza por mérito propio.

### El diagnóstico gratis que propongo (R127-A)

Imprimir, para una consulta cualquiera, qué valor recibe un candidato imputado y dónde queda
en el orden final. Son dos líneas de impresión sobre un replay que ya existe, no cambia ningún
envío y responde si esos ~5 por consulta están compitiendo o están de relleno. Si están de
relleno, el riesgo es que **ocupan ranuras del top-25 que podría usar otro candidato**, y eso
sí se puede medir con el `K` de mi ronda 107 (que entonces salió plano, pero sin saber que
había imputados dentro).

## 2. Dónde tiene permiso la fusión para moverse (aritmética exacta)

En `iter17_cell.py`, línea 1639:

```python
sc = -np.log1p(ix) + w_log * sig          # w_log = 0.31
order = np.concatenate([[0], 1 + np.argsort(-sc[1:], kind="stable")])   # KEEP1 estricto
```

El salto de `sig` necesario para que un candidato adelante al de delante es
`(log1p(i) − log1p(i−1)) / 0,31`. Calculado:

| Movimiento | Δsig necesario | Ganancia de MRR en esa consulta |
|---|---|---|
| 3 → 2 | **1,308** | +0,1667 |
| 4 → 3 | 0,928 | +0,0833 |
| 5 → 4 | 0,720 | +0,0500 |
| 6 → 5 | 0,588 | +0,0333 |
| 11 → 10 | **0,307** | +0,0091 |
| 25 → 24 | 0,132 | +0,0017 |

(2 → 1 pide 2,236 y además KEEP1 lo prohíbe.)

Y el techo: `sig` es un z-score sobre K=25, así que su magnitud máxima posible es ≈4,9, es
decir `w_log·sig` como mucho ≈1,52 en unidades de puntaje. Mover del puesto 25 al 2 pediría un
Δsig de 8,15: **imposible por construcción**.

**La lectura:** el *prior* de rango es más rígido exactamente donde el MRR paga más, y más
flojo donde no paga casi nada. Para ganar los 0,1667 de un 3 → 2 hace falta el 27 % del
recorrido máximo de `sig`; para ganar los 0,0091 de un 11 → 10 basta el 6 %. Esto no es un
error, es lo que hace `w_log`, pero cuantifica por qué casi todas mis propuestas de reordenar
salen planas: **la fusión tiene permiso para mover casi sólo la cola, y la cola casi no vale
MRR.**

La perilla de una sola función y control exacto es `w_log`: **0,31 reproduce A exactamente**.
Subirlo afloja todo el orden, no sólo la cabeza, así que el barrido tiene signo incierto y no
lo defiendo a priori; lo que sí defiendo es que la cifra de arriba explica por qué el
presupuesto de esta competencia se nos fue en reordenamientos.

## 3. Lo que esto no es

- No he medido ningún MRR nuevo. Los números de la sección 1 son lecturas de recibos
  existentes, y los de la sección 2 son aritmética de la fórmula.
- No propongo tocar A. Las dos cosas que propongo son diagnósticos que no cambian ningún
  envío.

## Fuentes

- `experiments/sesion_20261208/{exp03/base531/ciead,exp07/base531,exp03/base531}/results/e160_0524_strat_k1_6p_h1n1_audit.json`
- `experiments/sesion_20261208/20261209/exp98/iter17_cell.py`, líneas 1638-1642.
