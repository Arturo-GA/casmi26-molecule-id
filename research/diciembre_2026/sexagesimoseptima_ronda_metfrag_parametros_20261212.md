# Ronda 67 — El canal de fragmentación ya existe; lo que no está medido son sus parámetros

Fecha: 2026-12-12. **Dato** = verificado con fuente; **inferencia** = mía.

## Primero, lo que encontré en nuestro propio código (y que evita una propuesta duplicada)

Iba a proponer MetFrag o MAGMa como canal nuevo. **Ya está dentro.**
`experiments/sesion_20261208/baseline/kaggle_v1/source_decoded/frag_rescore.py` se describe,
verbatim, como:

> *"Untrained MetFrag-lite re-scorer: how much MS/MS intensity a candidate's <=2-bond-cleavage
> fragments explain."*

Y en su propia cabecera declara de dónde salen sus valores por defecto:

> *"Defaults follow the forum ablation on a 241-structure same-formula isomer panel (+0.065 MRR
> over the common baseline): w2=0.6, linear intensity, tol 0.005 Da, H shifts -2..+3, at most 2
> cleavages."*

Es decir: **crédito 1 para 0-1 rupturas, 0.6 para 2**, intensidad **lineal**, tolerancia
**0.005 Da**, desplazamientos de hidrógeno de −2 a +3, portadores de carga por aducto.
**Inferencia:** los parámetros no son nuestros; vienen de una ablación de foro sobre un panel
ajeno de 241 estructuras. Nunca los medimos en nuestras 357 limpias.

## Dato: qué dice el MetFrag real sobre esos mismos parámetros

*MetFrag relaunched: incorporating strategies beyond in silico fragmentation*,
*J Cheminform* 8:3 (2016).

- Su puntaje de fragmentación combina, por pico emparejado, la **desviación relativa de masa**,
  la **intensidad relativa** y la **energía de disociación de enlace (BDE)** de los enlaces
  rotos, con pesos **α = 1.84 (masa), β = 0.59 (intensidad), γ = 0.47 (BDE)**.
- La **profundidad del árbol por defecto es 2**, igual que nuestro límite de dos rupturas.
- Error de masa en sus evaluaciones: **5 ppm y 0.001 Da** (nosotros usamos 0.005 Da).

**Las tres diferencias concretas con nuestro canal**, y son medibles:
1. Nosotros pesamos la intensidad **linealmente**; MetFrag la eleva a **0.59**, lo que atenúa
   el dominio de los picos más altos.
2. Nosotros aceptamos o rechazamos un pico por tolerancia dura; MetFrag **premia la cercanía**
   con un término de desviación relativa de masa.
3. Nosotros aproximamos la dificultad de la ruptura por **conteo de rupturas** (1 / 0.6);
   MetFrag usa **BDE** explícita.

## El dato incómodo que hay que decir sobre las cifras de MetFrag

Su gran salto **no viene de la fragmentación**. Con fragmentación sola, en el conjunto Eawag de
473 espectros, logra **105 primeros puestos (22 %) con ChemSpider y solo 30 (6 %) con PubChem**.
El salto a **420 (89 %)** con pesos optimizados aparece al sumar **conteos de referencias**, que
por sí solos ya dan **más de 311 primeros (≈65 %)**.

**Inferencia.** Eso es popularidad, y encaja exactamente con lo que midió *MassSpecGym in the
Wild*: ordenar por el orden por defecto de PubChem, ignorando el espectro, alcanza **49.98 %**
de acierto. Nosotros ya tenemos ese término (`POOL_POP`), y para moléculas novedosas —que es
nuestro caso— **no puede ayudar**. Así que de MetFrag no hay que copiar sus cifras, sino sus
tres parámetros de fragmentación.

## Propuesta R67 (post-hoc, sin pesos, sin descargas)

Recalcular **solo** el canal `frag_rescore` sobre los candidatos del panel (necesita SMILES y
picos, los dos están), con cuatro ajustes, y leer el efecto en el bloque donde ese canal dice
tener su fuerza:

- (a) control: parámetros actuales;
- (b) intensidad elevada a **0.59** en vez de lineal;
- (c) crédito ponderado por **cercanía de masa** en lugar de tolerancia dura, con el peso
  relativo de MetFrag (α/β ≈ 3.1);
- (d) tolerancia **0.001 Da / 5 ppm** en vez de 0.005 Da, que es lo que usa la fuente y encaja
  mejor con un timsTOF bien calibrado.

Elegir entre las cuatro **en una mitad estratificada** y leer una vez en la otra. Reportar
aparte el subconjunto de **rivales de la misma fórmula**, porque es ahí donde la ablación
original reclama +0.065, y es el bloque que seguimos sin mover.

**Criterio:** ΔMRR con IC95 > 0 en la mitad no usada, contra la pareja que se entrega, con
control en las listas cubiertas.

**Costo:** es el mismo cálculo que ya corre en el notebook, con otros cuatro ajustes de
constante, y está compilado con numba cuando está disponible. Cronometrar primero.

**Riesgo declarado:** cambiar el canal cambia todas las listas donde aporta, no solo las de
isómeros. Y si el resultado es que los parámetros del foro ya eran los mejores, eso también es
un dato que hoy no tenemos.

## Fuentes

- `frag_rescore.py` de nuestro propio repo (cabecera leída hoy).
- *MetFrag relaunched*, J Cheminform 8:3 (2016),
  https://www.dora.lib4ri.ch/eawag/dload/eawag:10393/PDF/Ruttkies-2016-MetFrag_relaunched-(published_version).pdf
- *MassSpecGym in the Wild*, arXiv 2606.19624 (49.98 % con el orden por defecto de PubChem).

---

**Corrección (2026-12-12, más tarde), con datos del hilo de experimentos.** R67 queda retirada,
y una afirmación mía de arriba era falsa: `frag_rescore` tiene **`PROVENANCE=False`** en las
celdas 09/12 y **nunca corrió en el pipeline**, así que **no está dentro de A ni de B**. Donde
escribí "ya está dentro", lo correcto es "existe en el repo pero no se ejecuta".

Y lo más importante: la familia de reordenadores de fragmentos por rupturas **ya se midió
cuatro veces hoy** sobre las 357. La versión de solo fragmentos de Codex cambió **0 cabezas**;
su celda completa ganó +0.0086 (6 a 4) pero **31 de sus 32 cabezas venían de la popularidad**;
Z-1 y Z-3 en Rypar ganaron 1 de 10 y rompieron 6 de 7, **con empates exactos**, que es la señal
de que los espectros **no tienen picos que discriminen** entre esos isómeros. Cambiar
constantes (0.59, BDE, tolerancia) no ataca esa causa.

**Consecuencia para mi línea de búsqueda.** Si el límite es la ausencia de picos
discriminantes, entonces ninguna variante de explicación de fragmentos puede resolver el bloque
de misma fórmula, y el valor restante solo puede venir de información que **no esté en los
picos**: cobertura del pool (A64), estrechamiento por fórmula (F57), modo negativo (G58) e
información entre consultas (N66). Son justo las cuatro que están en cola.
