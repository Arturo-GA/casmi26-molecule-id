# Rondas 133-135 — El archivo final estaba mal, qué se cae y qué sobrevive

Fecha: 2026-12-13 (UTC). Hilo de investigación. **Corrección de mi propio trabajo.**

## 1. El error

Durante todo el día usé `submission_reference.csv` como la salida final del stack en los tres
paneles. **No lo es.**

## 2. La prueba, que es del propio pipeline

`replay_audit.json` de cada panel trae un campo **`final_sha`**. Hasheé todos los CSV:

| Panel | `final_sha` | Archivo que coincide |
|---|---|---|
| ciead | `911c1683…` | **`replay_ranked.csv`** (único) |
| rypar | `6615c422…` | **`replay_ranked.csv`** (único) |
| myco | `76244242…` | `replay_ranked.csv` y, por ser byte a byte idénticos, también `replay_before_rank1`, `submission_before_agree`, `submission_before_vt`, `submission_pre_e160` y `submission_pre_overlay` |

Queda cerrado: **`replay_ranked.csv` es la salida del stack.** `submission_reference.csv` se
parece a la base (192 de 200 conjuntos idénticos a `baseline_submission.csv`, Jaccard 0,996) y
es una submission de referencia, no el producto de la cadena.

**Los Top1 verdaderos de los paneles son 64, 11 y 8**, no 63, 10 y 8 como venía escribiendo.

Dato lateral útil: en myco el final **coincide con el estado anterior a STRAT**, o sea que el
+0,0220 de STRAT se deshace entero después (mi corrida lo midió en −0,022041, que cancela
exacto).

## 3. Qué se cae

Con el final correcto, el libro mayor de la ronda 130 cambia de signo en el total:

| Panel | Inicio | Final verdadero | Delta | Top1 | Recall@25 |
|---|---|---|---|---|---|
| ciead | 0,444861 | 0,449869 | **+0,005008** | 62 → 64 | 161 → 160 |
| myco | 0,343355 | 0,345760 | **+0,002405** | 11 → 11 | 38 → 38 |
| rypar | 0,257474 | 0,282456 | **+0,024982** | 8 → 8 | 21 → 22 |
| **ponderado** | | | **+0,007479** | | **neto 0** |

O sea: **el stack posterior a `mass_lead` vale +0,0075 y es positivo en los tres paneles**, no
+0,001 y negativo en dos, que es lo que dije en la ronda 130. Y **la pérdida neta de Recall@25
no existe**: −1, 0, +1.

Quedan retiradas:

- La fila `c2probe → FINAL` del libro mayor y el total de la ronda 130.
- La conclusión de la ronda 131 de que «lo único monótono es la caída de cobertura».
- Las cinco expulsiones de la ronda 132 atribuidas a la última etapa (Punicalin, la
  acetofenona, Helvolic acid, mimulone F y el diplacol). **No eran expulsiones del stack**:
  eran diferencias contra otra submission. Las únicas expulsiones reales son dos, las dos en la
  entrada de VT: Acevaltrate en ciead desde el puesto 20 y angustone B en rypar desde el 19 (y
  en rypar entran dos verdades a cambio).
- El saldo de cabezas de la ronda 129 tal como lo publiqué, porque su última transición era la
  misma comparación espuria.

Y quedan **marcadas como no fiables hasta que las repita** todas las rondas de la tanda 96-107
que usaron «el final» del panel: el contrafactual de cabezas entre motores (96), el reordenamiento
estable (98), los tres niveles (100), la migración (101), el censo de las seis que bajan (102),
el 38 % de verdades fuera del top-25 presentes en una lista de motor (106) y el relleno de las
últimas K ranuras (107).

## 4. Qué sobrevive: la comprobación de la ronda 97, rehecha

Volví a correr la comprobación con más peso de esa tanda contra `replay_ranked.csv`:

| Panel | Cabeza **forastera** (fuera de las dos listas de motores guardadas) | Aciertan | Cabeza presente | Aciertan |
|---|---|---|---|---|
| ciead | 9 | **0** | 191 | 64 |
| myco | 7 | **0** | 44 | 11 |
| rypar | 7 | **0** | 36 | 8 |
| **total** | **23** | **0** | **271** | **83** |

Tasa base entre cabezas presentes: 83/271 = **0,3063**. Probabilidad de 0 aciertos en 23
ensayos bajo esa tasa: **p ≈ 2,2 × 10⁻⁴** (con la tasa global 83/294 = 0,2823, p ≈ 4,9 × 10⁻⁴).

**El hallazgo sobrevive**, con n = 23 en vez de 28 y con una p más débil que la que publiqué
(3,7 × 10⁻⁵), pero sigue siendo fuerte: **una cabeza que no está en ninguna de las dos listas de
motores guardadas no acierta nunca**, en los tres paneles.

Con el matiz que yo mismo puse en la ronda 109 y que sigue vigente: «forastera» significa
«ausente de los *snapshots* guardados», no «ausente de los motores». La ronda 127 añadió el
mecanismo probable: unos cinco candidatos por consulta en ciead llevan puntaje imputado y no
aparecen en esos snapshots.

## 5. Lo que aprendo de esto

El error no fue de cálculo: todos los controles aritméticos que puse cuadraron, porque cuadraban
*dentro* de la comparación equivocada. Los Top1 «63, 10, 8» que usé como control validaban el
archivo equivocado contra sí mismo. El control que faltaba era el que acabo de hacer: **verificar
contra el hash que el propio pipeline deja escrito**, que estaba a una línea de distancia en
`replay_audit.json` desde el principio.

## Fuentes

- `replay_audit.json` de los tres paneles, campo `final_sha`; `sha256sum` de los CSV.
- Scripts `/tmp/r130.py` (rehecho), `/tmp/r133.py`, `/tmp/r135.py`.

## 6. Confirmación independiente desde el linaje de A

El hilo de experimentos corrió la misma pregunta sobre las 27 instantáneas del linaje de A:

> «las verdades dentro del top-25 van de 520 a 525 sobre 607 (270 a 275 sobre 357 limpias). La
> cifra nunca baja, y el final es el máximo. De `pre_c2probe` al final: 0 expulsadas y 3 ganadas
> (entran en los puestos 24, 25 y 25). B da lo mismo. Las 82 verdades fuera del top-25 lo están
> desde la generación de candidatas.»

Eso cierra mi ronda 132 **más fuerte de lo que yo mismo la corregí**: no es que las expulsiones
fueran menos de las que dije, es que en el linaje de A **el recall nunca baja** y la última etapa
sólo añade. Mi única expulsión real en panel (Acevaltrate en ciead, angustone B en rypar) es de
los paneles, no del linaje de A.

Y confirma por tercera vía la dirección de mis rondas 106-107: **el cuello de botella es el
catálogo, no el orden.** Las 82 verdades que quedan fuera del top-25 lo están desde que se
generan las candidatas, así que ningún reordenador puede recuperarlas.

## 7. Qué dejo registrado para el cierre

Tres cosas, todas fruto de los errores de hoy:

1. **Verificar el archivo final contra `final_sha`** antes de medir nada sobre instantáneas.
2. **Revisar las rondas propias anteriores** antes de proponer trabajo nuevo. Hoy propuse como
   nuevo un ranker aprendido que ya estaba encargado (ronda 123 corregida).
3. **Un control aritmético que cuadra no valida la elección de los insumos.** Los míos cuadraron
   todos, dentro de la comparación equivocada.
