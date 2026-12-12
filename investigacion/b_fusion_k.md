# Tres formas de fabricar un segundo final: ninguna de las dos nuevas sirve, y la hipótesis que las motivaba es falsa

**12-dic-2026 · medición en CPU, 0 envíos, 0 GPU · `exp102/b2.py`, `exp102/b3.py`, `exp102/f1.py`**

## 0. A contra B en las 248 memorizadas: la hipótesis NO se confirma

La idea era que A (59637501) ganaría donde la biblioteca puede recordar la respuesta y B (59681180, sin
STRAT) donde no, lo que justificaría el par por regímenes complementarios. **No es lo que pasa.**

| Subconjunto | n | A | B (sin STRAT) | Δ (B − A) | IC95 | Cabezas distintas |
|---|---|---|---|---|---|---|
| np250 **memorizado** (verdad en el train) | 248 | 0,93820 | **0,94593** | **+0,00773** | [+0,00101, +0,01579] | 5 |
| **357 limpias** (p294 + p63) | 357 | 0,44106 | **0,45660** | **+0,01555** | [+0,00881, +0,02267] | 14 |
| Las 607 completas | 607 | 0,64492 | **0,65722** | +0,01230 | [+0,00714, +0,01775] | 19 |

**B gana en los dos regímenes**, y en los dos el intervalo excluye el cero. P(B peor que A) = 0,013 en las
memorizadas y 0,000 en las limpias.

Esto es más informativo que la hipótesis original, y conviene decirlo sin adornos: **el panel entero
prefiere B, y solo el test real prefiere A** (0,532 contra 0,529 en el tablero público). No hay dos
regímenes; hay **dos instrumentos de medida que se contradicen**, y uno de ellos —el tablero— es una
muestra del test que de verdad puntúa.

Esto no invalida el par A + B, pero cambia su razón de ser: no es una cobertura de dos regímenes
complementarios, es una **cobertura entre dos instrumentos que discrepan**. Y refuerza que **A debe ser
la final principal**: es la única de las dos que ha demostrado 0,532 en datos reales del concurso.

## 1. La k de la fusión por rango recíproco: imposible por construcción

Decodifiqué el módulo empaquetado de la celda que hace la fusión. Dice, textualmente:

> `# True-Benchmark Verified: FUSE_KEEP1 = True (lock Rank 1 unconditionally, fuse Ranks 2-25 with 6P!)`

y su configuración registra `'force_lock_r1': _FORCE_LOCK_R1, 'step6_keep1': True`.

**La fusión bloquea el puesto 1 incondicionalmente y solo fusiona los puestos 2 a 25.** Por tanto
cambiar la constante k, o pasar a Borda, **no puede mover ni una sola cabeza**: el criterio de «al menos
50 primeros puestos distintos» es inalcanzable por esta vía, no por poco, sino estructuralmente.

Quién decide el puesto 1: la cabeza previa (el intercambio neuronal de rango 1 con nuestras guardas,
`_LIB_GUARD = 0.825`, `_W_SPEC_FC = 0.35`), no la fusión por rango recíproco. La k ahí no existe.

## 2. Intercambiar los puestos 1 y 2 donde el margen es casi nulo: falla

El supuesto era que, donde el ranker no distingue las dos candidatas, p(verdad en 1) ≈ p(verdad en 2) y
el intercambio sería gratis. **Los deciles del margen lo desmienten:** incluso en el decil **más
estrecho**, el puesto 1 sigue siendo claramente mejor.

| Decil de \|margen\| (A) | n | Verdad en 1 | Verdad en 2 | p1 − p2 |
|---|---|---|---|---|
| 1 (\|margen\| ≤ 0,071) | 31 | **0,39** [0,24–0,56] | 0,13 [0,05–0,29] | **+0,26** |
| 2 (≤ 0,148) | 30 | 0,47 | 0,33 | +0,13 |
| 5 (≤ 0,500) | 30 | 0,33 | 0,20 | +0,13 |
| 10 (≤ 4,312) | 31 | 0,13 | 0,23 | −0,10 |

El puesto 1 gana en nueve de los diez deciles. **Nunca hay una zona donde p1 − p2 deje de distinguirse de
cero por abajo**, que es la premisa que el método necesitaba.

Resultado del protocolo completo (corte elegido en la mitad A, validado en la mitad B):

| Arranque | Corte | Cabezas cambiadas | ΔMRR en las 357 | IC95 | Veredicto |
|---|---|---|---|---|---|
| A = 59637501 | ≤ 0,072 | **31** de 302 | **−0,01325** | [−0,02649, 0,00000] | **FALLA** |
| sin STRAT = 59681180 | ≤ 0,064 | **31** de 301 | **−0,01661** | [−0,02990, −0,00332] | **FALLA** |

Falla por los dos lados a la vez: **no llega a 50 cabezas** (31) y **pierde el triple del límite** de
0,005. Y es peor de lo que parece: para llegar a 50 cabezas habría que abrir el corte a ≈ 0,37, donde la
pérdida sube a −0,037, siete veces el límite. En las 357 limpias eso son 20 verdades perdidas contra 9
ganadas.

## 3. Comparación de los tres candidatos a B

| Candidato | Cabezas distintas de A | Coste en las 357 limpias | ¿Cumple? |
|---|---|---|---|
| **59681180 sin STRAT** | **19** (de 607), 14 de las limpias | **+0,0156 (gana)** | **sí, y con margen** |
| k de la fusión / Borda | **0**, imposible | — | no, por construcción |
| Intercambio 1↔2 margen bajo | 31 | −0,0133 a −0,0166 | no, por los dos lados |

**El mejor B sigue siendo 59681180**, y es el único de los tres que no empeora nada. Las dos vías nuevas
quedan cerradas con números.

Una observación que conviene no perder: las tres vías intentaban **fabricar divergencia**, y las dos que
podían hacerlo solo lo lograban **rompiendo cabezas correctas**. Con 0,532 a un milésimo del bronce y
cada cabeza del panel limpio valiendo 0,00280, fabricar divergencia por fabricarla es comprar riesgo sin
comprar nada más. La divergencia útil es la que trae consigo una hipótesis distinta —y eso es exactamente
lo que 59681180 ya es: la hipótesis de que STRAT perjudica.

## Reproducir

```powershell
cd C:\Users\MSI\Documents\KAGGLE\CASMI\exp102
$py = 'C:\Users\MSI\Documents\Codex\Proyectos\casmi26-molecule-id\.venv\Scripts\python.exe'
& $py -B -W ignore b3.py   # A contra B por regimen
& $py -B -W ignore b2.py   # intercambio 1 y 2 con margen bajo
& $py -B -W ignore f1.py   # tabla de finales
```
