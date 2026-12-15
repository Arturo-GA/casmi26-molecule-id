# Ronda 114 — Lo que miden otros equipos en sus repositorios públicos

Fecha: 2026-12-13. Repositorios públicos de GitHub de otros participantes, leídos como
fuentes externas. **Todo lo que sigue son afirmaciones de terceros que no he verificado**, y
los tres equipos declaran puntajes públicos por debajo del nuestro, así que sus techos pueden
reflejar sus propias tuberías y no la tarea.

## 1. Corroboración independiente: las fuentes externas no sirven

`senanurcetin/enveda-casmi26` publica un estudio llamado «External-source feasibility» con
esta conclusión literal:

> «MassBank leaves 0/491 novel molecules; expanded GNPS leaves 7/936, below the declared
> minimum of 30»

Es decir: **MassBank no aporta ni una sola de 491 moléculas novedosas, y un GNPS ampliado
aporta 7 de 936**, por debajo del mínimo que ellos mismos se habían fijado.

Eso cierra desde fuera la veta que yo abrí en la ronda 105 y que experimentos ya había
puesto al final de la cola. No es sólo que nuestro `extlib` falle 0 de 17: otro equipo midió
lo mismo sobre poblaciones mucho mayores y con dos fuentes. **Retiro definitivamente el pedido
de la ronda 105.**

## 2. El techo de la clase 3, con una cifra

El mismo repositorio, en «Candidate/ranking loss diagnosis»:

> «C3 lacks the true candidate for 224/250 queries; fixed-list oracle MRR ceiling is 0.1040»

O sea que en su partición, la clase 3 **no tiene el candidato correcto en 224 de 250
consultas**, y el techo con lista fija —un oráculo que ordenara perfectamente lo que hay— es
**0,1040 de MRR**.

Comparación con lo nuestro, de la ronda 86: nuestra clase 3 da MRR 0,1198 en la base y 0,1284
en arm1 y exp64. **Estamos por encima de ese techo de oráculo.** Si la cifra transfiere, no hay
nada más que ganar en clase 3 reordenando: lo único que la movería es generar el candidato,
que es la función de VT. Eso explica por qué todas mis rondas de reordenamiento salieron planas
en clase 3, y por qué quitar VT costó −0,049 en público.

Esto es lo más útil de la ronda: **da una razón externa y cuantificada para dejar de buscar
margen en clase 3 por la vía del orden.**

## 3. Confirmación de que np250 es la única partición que predice

`shiferaxa/casmi26` dice, de su propia experiencia:

> «The only split that has predicted the public leaderboard is the 250 structures the host
> measured on the test instrument (`ingest_lib == enveda-np-examples`)»

y añade:

> «Random held-out training structures predicted the opposite ordering of three rankers and
> were wrong on the board.»

Dos cosas. Primera: confirma desde fuera la regla que el thread de experimentos viene
aplicando, que np250 es la compuerta. Segunda, y me toca directamente: **las particiones
construidas a mano predijeron el orden inverso de tres rankers**. Es exactamente lo que me pasó
con R98, que ganaba en los tres paneles y perdió en A y B. No fue mala suerte, es el modo de
fallo documentado de este tipo de validación.

## 4. Contexto de puntajes y de ancestro común

- `senanurcetin` declara 0,309 público con su tubería original, 0,420 con una base externa
  «v4n» y 0,422 con la fusión de listas.
- `shiferaxa` describe la tubería pública de `prvsiyan` y `haideptry` bajo Apache 2.0, con
  candidatos a 8,5 ppm sobre unas 712 000 estructuras de COCONUT más el entrenamiento, y
  cuatro canales de evidencia: biblioteca por entropía, análogos por Tanimoto tras
  desplazamiento de masa, fragmentación por roturas de uno o dos enlaces, y producto punto de
  la huella con los logits de un transformador espectro-a-huella, fusionados con un ranker
  por gradiente.

Ese es el mismo ancestro de nuestra pila. Nuestro 0,532 está por encima de los tres, y los
cuatro canales que describen son los que ya tenemos.

- `BowenJin0105/CASMI2026` es un plan de trabajo, sin resultados. Su único dato nuevo para
  nosotros es un recuento verificado localmente: `train.parquet` tiene **2 539 608 espectros y
  18 columnas**.

## Qué cambia y qué no

Cambia: cierro la veta de fuentes externas de espectros, y dejo de proponer reordenamientos
pensando en clase 3. Ambas con cifra externa, no con intuición.

No cambia: nada de lo anterior es verificable desde aquí, y los tres equipos están por debajo
de nuestro público. Un techo medido sobre una tubería de 0,309 no es necesariamente el techo de
una de 0,532. Lo tomo como evidencia que concuerda con la nuestra, no como demostración.

---

## Ronda 115 — El detalle del mismo estudio, y lo único positivo que contiene

Leí los dos informes completos de `senanurcetin/enveda-casmi26`
(`docs/studies/external-source-validation.md` y `reports/candidate_loss_review.md`). Hay cuatro
cosas que nos tocan.

### 1. El presupuesto de generación es lo único que les dio positivo

Compararon tres presupuestos del generador de análogos, con tope duro y preservando los
candidatos previos: **15 semillas / 300 propuestas** (histórico), **30 / 900** (ampliado) y
**60 / 1800** (extendido). Sobre 300 familias internas nunca abiertas, la cobertura de la
verdad en clase 3 fue:

| Presupuesto | Cobertura C3 |
|---|---|
| 15 / 300 | 31 de 300 |
| 30 / 900 | 37 de 300 |
| 60 / 1800 | 40 de 300 |

- Ampliado menos histórico: **+0,0200, IC 95 % [+0,0033, +0,0367]** — intervalo que no cruza cero.
- Extendido menos ampliado: +0,0100 [0,0000, +0,0233] — no resuelto.

**Es el único resultado positivo con intervalo limpio de todo su trabajo**, y cae justo en el
canal que nosotros sabemos que importa: quitar VT costó −0,049 en público. Duplicar el
presupuesto de generación pagó; cuadruplicarlo no está demostrado.

### 2. Por qué falló mi R98, dicho por otra vía

En su tabla de variantes de clase 3, la variante `membership_only` da **MRR 0,0054**, con 12
aciertos en el top-25 y **0 primeros puestos**, frente a 0,0373 del modelo completo. Es decir
que la pertenencia a una lista, por sí sola, es casi inútil como señal de orden. Mi
reordenamiento por procedencia era exactamente eso.

### 3. Qué canal sostiene la clase 3

Mismo cuadro, quitando un canal cada vez (MRR de población completa, 250 moléculas):

| Variante | MRR C3 | Top-1 |
|---|---|---|
| completo | 0,0373 | 6 |
| sin D4 (explicación de fragmentos) | **0,0306** | 3 |
| sin D1 (biblioteca) | 0,0315 | 4 |
| sin D2 (análogos) | 0,0344 | 5 |
| sin D3 (huella aprendida) | 0,0372 | 6 |
| **sin rasgos de generador** | **0,0565** | **11** |

Dos lecturas. La huella aprendida (D3) **no aporta nada** en clase 3: quitarla deja el MRR
igual. Y quitar los *rasgos* del generador —no los candidatos, los rasgos— sube el MRR de
0,0373 a 0,0565 y casi duplica los primeros puestos. Ellos mismos avisan de que el intervalo
conjunto cruza cero y no lo promueven.

### 4. La entropía no es un diferenciador

En clase 1 compararon su similitud de entropía contra un coseno óptimo no aprendido: MRR
0,3945 frente a 0,3801, diferencia pareada **−0,0145 [−0,0311, +0,0022]**. No establece ventaja
de la entropía. Nuestra pila usa entropía con pesado por entropía; según esto, eso no nos
distingue de un coseno bien hecho.

### Cifras de contexto del mismo estudio

- Las tres auditorías de fuentes recorren las **2 539 608 filas** de entrenamiento y reportan
  cero etiquetas no parseables.
- MassBank 2026.03, sólo registros con CC0 explícito: 491 moléculas elegibles / 4 567 espectros,
  **491 excluidas por solape**, 0 novedosas.
- GNPS2, dos bibliotecas de contribución directa: 85 / 95, 78 excluidas, 7 novedosas.
- GNPS comunidad ampliado: 936 / 3 051, 929 excluidas, **los mismos 7**.
- Su estudio de corpus purgado eliminó **261 826 de 2 539 608** espectros de entrenamiento.
- Techos de oráculo de candidatos: C1 y C2 **0,9840**, C3 **0,1040**.

### Límites

Sus presupuestos de generación son de **su** generador de análogos por transformaciones, no de
nuestro VT, así que el +0,0200 no se traslada sin más. Y todo esto son cifras de un tercero
sobre una tubería de 0,309 a 0,422 de público.
