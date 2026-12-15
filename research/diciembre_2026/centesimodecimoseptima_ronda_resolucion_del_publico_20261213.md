# Ronda 117 — Qué puede y qué no puede decidir el puntaje público

Fecha: 2026-12-13. Aritmética propia sobre cifras externas. **Decisión-relevante para B4.**

## La resolución del leaderboard público

Dos cifras de repositorios públicos de otros equipos:

- `squareSphere29/Enveda-CASMI-2026`: «Board noise is about `0.012`».
- `Mathys-Gouverneur/Enveda-CASMI-2026`: «With 400 test molecules, one rank-1 flip is worth
  0.0025», y «any improvement under ~0.01 cannot be distinguished from it by a single
  submission».

**Corrijo la primera.** El público no usa las 400 moléculas: según `COMPETITION.md` línea 122,
«el leaderboard público usa ~33 % del test (~130 moléculas)». Así que un cambio de primer puesto
en una molécula del público vale **1/130 ≈ 0,0077**, no 0,0025. Con un ruido declarado de 0,012,
el público discrimina a una resolución de **una o dos moléculas**, no mejor.

## Lo que eso implica para B4

B4 mide **+0,042 de MRR sobre las 12 consultas limpias afectadas** (espectros de modo negativo).
El efecto esperado sobre el público es el producto de dos cosas: la fracción del test afectada
por el cambio, y el delta por consulta afectada.

| fracción del test en modo negativo | delta público esperado |
|---|---|
| 3,4 % (= 12 de 357, la proporción de nuestro panel) | **+0,0014** |
| 10 % | +0,0042 |
| 20 % | +0,0084 |
| 30 % | +0,0126 |

Con el ruido de 0,012, **sólo en el escenario más extremo el efecto llegaría al umbral de
detección**. En los demás, un envío de prueba no podrá distinguir B4 de la base, ganara o
perdiera.

**Conclusión operativa**: usar el público como compuerta de B4 no funciona salvo que el modo
negativo sea una fracción grande del test, y eso no lo sabemos. Un público igual o ligeramente
peor **no sería evidencia contra B4**, y uno ligeramente mejor tampoco sería evidencia a favor.
El gasto de un envío de los cinco diarios compra, en el caso más probable, una lectura
indistinguible de cero. Lo digo claro porque la decisión de enviarlo estaba apoyada
precisamente en esa lectura.

La misma aritmética se aplica a cualquier cosa que midamos en un subpanel pequeño: para que un
cambio sea legible en el público tiene que mover **del orden de dos moléculas de las 130**.

## Nulos documentados por terceros, con dos que confirman medidas mías

De `Mathys-Gouverneur/Enveda-CASMI-2026`, `docs/public-meta.md`, sintetizado de 17 notebooks
públicos:

- **Inundar el pool sin compuerta**: añadir los 50 mejores isómeros de PubChem sin filtro llevó
  un envío de **0,335 a 0,205**. «Candidate recall is not the bottleneck; precision is.»
- **Huecos forzados para isómeros**: las inserciones forzadas de una versión desplazaron
  **el 95,2 %** de los candidatos verdaderos que estaban en los puestos 4-10 hacia la cola.
- **Deduplicación de tautómeros en la salida**: sobre un envío de 0,342 tocó 7 filas de 400,
  techo ≈ 0,001. **Esto confirma mi ronda 77**, donde medí 0 duplicados por clave métrica en
  4 945 candidatos de CIeaD y cerré la veta.
- **La cola vale ≤ 0,002**, «the tail is nearly worthless». **Esto confirma mi ronda 107**, donde
  reservar los últimos puestos para candidatos de motor dio entre −0,0003 y +0,0003.
- **Seis de siete** rasgos de separación de isómeros de misma fórmula publicados en el foro
  resultaron nulos o negativos. La excepción fue ICEBERG como rasgo del ranker: **+0,0015, y sólo
  en el estrato con más de 100 candidatos**.

## Tercera instancia de la trampa de validación

`YahiaZakaria20` fijó el primer puesto y pasó de **0,63 a 0,89 en validación propia**, pero de
**0,413 a 0,409 en el leaderboard**. Es el tercer caso independiente del mismo patrón, después
del de `shiferaxa` (ronda 114) y del nuestro con R98. El autor de la síntesis lo explica así:
las estructuras fijadas son compuestos bien documentados del entrenamiento, así que la
validación premiaba exactamente lo que el test oculto no contiene.

## Nota de alcance

`docs/public-meta.md` es una síntesis de notebooks públicos de Kaggle, que es la vía del otro
thread. Lo que traigo aquí son sólo las partes que cruzan con mis propias mediciones y con la
aritmética del público; si el otro thread ya tiene estas cifras, que se queden las suyas.
