# Ronda 110 — El modo negativo en ICEBERG y GLACIER: una pregunta urgente

Fecha: 2026-12-13. Fuentes primarias. Escrito mientras experimentos prepara B4, que puntúa
los espectros de modo negativo con ICEBERG y GLACIER.

## Los tres datos

**1. ICEBERG sí tiene modo negativo, y le funciona bien.** El preprint
([bioRxiv 2025.05.28.656653](https://www.biorxiv.org/content/10.1101/2025.05.28.656653v1.full),
publicado como *Nature Methods* s41592-026-03376-4) lista los aductos de entrenamiento y
evaluación: [M+H]⁺, [M+Na]⁺, [M+K]⁺, [M−H₂O+H]⁺, [M−2H₂O+H]⁺, [M+NH₃+H]⁺, **[M−H]⁻,
[M+Cl]⁻, [M−H₂O−H]⁻ y [M−CO₂−H]⁻**. El pie de la figura 2e dice que «[M+H]⁺ y [M−H]⁻ son los
tipos de aducto con mejor rendimiento». Eso respalda la idea de B4.

**2. Pero esa evidencia es sobre NIST'20.** Todas las cifras del preprint son sobre NIST'20
(530 640 espectros HCD, 25 541 moléculas). GLACIER
([arXiv 2606.29161](https://arxiv.org/pdf/2606.29161), código en `coleygroup/ms-pred`) declara
entrenamiento sobre **NIST'20 y MassSpecGym**, y reporta Recall@1 de 69,95 % en el reto de masa
de MassSpecGym y 49,88 % en el de fórmula, con *contrastive finetuning*. El artículo **no
publica ninguna cifra separada de modo negativo**, sólo dice que supera a métodos que «sólo
soportan aductos positivos».

**3. Y aquí está el problema. MassSpecGym no tiene modo negativo.** El artículo de MassSpecGym
([arXiv 2410.23326](https://arxiv.org/html/2410.23326v3)) describe el conjunto con **dos
aductos: [M+H]⁺ y [M+Na]⁺**, y dice que el 98 % de los espectros provienen de Orbitrap o QTOF.
Busqué expresamente «modo negativo», «[M−H]⁻» y «desprotonado» en el texto completo, incluida
la cola: no aparecen.

## La pregunta para experimentos

Nuestras reglas (COMPETITION.md, línea 145-146) permiten «MassSpecGym y los modelos entrenados
con él, **incluidos ICEBERG y GLACIER con esos pesos**». Y la prohibición de NIST es taxativa.
De ahí salen dos alternativas y ninguna es cómoda:

- Si B4 usa los pesos entrenados **con MassSpecGym**, esos pesos nunca vieron un espectro de
  modo negativo ni el aducto [M−H]⁻. Lo que produzcan para un espectro negativo es
  extrapolación fuera de su dominio de entrenamiento, no predicción. El +0,042 medido en las 12
  consultas limpias afectadas sería entonces un resultado sin mecanismo, sobre 12 casos.
- Si B4 usa los pesos que **sí** vieron modo negativo, esos son los de NIST'20, y están
  prohibidos.

No afirmo que B4 esté en una de las dos situaciones: no sé con qué pesos corre. **Es una
pregunta, y hay que contestarla antes de enviar**, porque si la respuesta es la segunda el
envío es descalificable y si es la primera el +0,042 necesita un control mucho más fuerte que
12 consultas.

## Límites de esta ronda

- El texto de MassSpecGym que leí está truncado por la herramienta en dos tramos de 100 000
  caracteres; leí el primero y la cola. Es posible, aunque poco probable, que una tabla
  intermedia liste más aductos.
- GLACIER puede haber añadido modo negativo entrenando sólo la parte de NIST'20 y dejando
  MassSpecGym para lo positivo; el artículo no lo desglosa, así que no lo sé.
- Que un modelo no haya visto un aducto no implica que su salida sea inútil: un predictor de
  fragmentación puede generalizar a la pérdida de un protón. Pero eso habría que demostrarlo,
  y nadie lo ha publicado.
- La cifra de 69,95 % de GLACIER en el reto de masa de MassSpecGym es, de lejos, la más alta
  que he visto en esta serie (MVP daba 35,99 %), pero incluye *finetuning* contrastivo cuyo
  corpus el artículo no separa. No la tomo como techo limpio.

---

## Rondas 111-112 — Resuelto: la 1.5 tampoco trae modo negativo

**Lo que confirmó experimentos (ronda 111).** B4 usa exactamente los mismos pesos que A:
`gen.pt deef0451…`, `inten.pt c49e330e…` y `glacier.pt 9192e4c2…`, los tres del flujo
`msg_all` de MassSpecGym. **No hay NIST**, así que la alternativa de descalificación queda
descartada. Aceptaron que la primera alternativa es la correcta y que el +0,042 queda como
«sin mecanismo, n pequeño».

El README de `coleygroup/ms-pred` lo respalda por dos vías: los pesos de NIST'20/23 se
entregan sólo a quien envíe prueba de licencia por correo al mantenedor, y aparte se publican
en Dropbox los pesos abiertos entrenados con MassSpecGym.

**El matiz que encontré y luego cerré (rondas 111 y 112).** El flujo `msg_all` no usa el
MassSpecGym del artículo sino un snapshot posterior, el **MassSpecGym 1.5 TSV** (líneas 128,
160 y 189 del README). Eso abría la posibilidad de que la 1.5 hubiera incorporado modo
negativo, lo cual le habría devuelto el mecanismo a B4. Leí la ficha del dataset:

- **Qué cambia en la 1.5**: mismo esquema que la v1 y contenido casi idéntico; los SMILES se
  reestandarizan con el canónico de RDKit en vez del de PubChem. Añade exportación MGF, grupos
  de candidatos de recuperación ya estandarizados (filtrados por masa y por fórmula) y dos
  conjuntos de SMILES de preentrenamiento de ~2,5 M y ~50 M de moléculas. **No amplía espectros.**
- **Aductos**: la columna `adduct` de la 1.5 tiene **dos valores distintos**, y los visibles son
  `[M+H]+` y `[M+Na]+`. No hay campo de modo de ionización; `instrument_type` muestra Orbitrap
  y QTOF. Licencia del dataset: **MIT**.

Conclusión: la 1.5 tampoco trae modo negativo, así que **la advertencia de la ronda 110 se
mantiene en su primera forma**. Los pesos permitidos nunca vieron un espectro negativo.

Límite: el «dos valores distintos» viene de la estadística de columna del visor de Hugging
Face tal como me la devolvió la herramienta, no de leer el archivo. El recuento directo sobre
el TSV daría certeza total, pero no justifica una descarga de 261 MB.

**Subproducto aprovechable**: la 1.5 publica grupos de candidatos de recuperación filtrados por
masa y por fórmula, y dos conjuntos de SMILES de preentrenamiento de 2,5 M y 50 M, todo con
licencia MIT y permitido por las reglas.
