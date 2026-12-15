# Ronda 63 — Dos cierres más, dichos cortos

Fecha: 2026-12-12. **Dato** = verificado con fuente; **inferencia** = mía.

## 1. MassID / DecoID2 — cerrado

*MassID provides near complete annotation of metabolomics data with identification
probabilities*, biorxiv 2026.02.11.704864.

**Dato.** Es una **tubería en la nube** para metabolómica no dirigida. Su base tiene unos
**280 000 compuestos y más de 1.8 millones de espectros MS/MS**, a partir de datos internos,
HMDB, LIPID MAPS, RefMet y GNPS, más espectros predichos con CFM-ID 4.0. El módulo DecoID2
calcula una probabilidad posterior por candidato combinando **similitud de entropía**,
desviación de **tiempo de retención** (bosque aleatorio) y patrón isotópico, con una opción
explícita de **"desconocido"** en cada conjunto, de modo que las probabilidades suman 1.
Cifras: exactitud del primer puesto **74 %** (DecoID2) frente a 63 % (DecoID), AUROC 0.85
frente a 0.70, y 356 de 418 compuestos de nivel MSI 1 identificados con FDR < 5 %.

**Lo que lo cierra, en tres líneas.**
1. Los candidatos están **limitados a su base**: el artículo no ofrece método para ordenar
   estructuras nuevas más allá del comodín "desconocido". Nuestro problema es justo el
   contrario.
2. Usa **tiempo de retención**, que la competencia no entrega.
3. El preprint está bajo CC BY-NC-ND y su campo de acceso dice *restricted*; no consta
   descarga de código, pesos ni base.

**Dato adyacente que confirma algo nuestro.** Vuelve a aparecer la **similitud de entropía**
como núcleo del puntaje. Ya la medimos: en exp57 subió el coseno de .42654 a .43776 mientras
el Top-1 de isómeros caía de 114 a 108 y el MRR de .70083 a .67362, IC95
[−.04867, −.00705]. No la reabro sin un motivo nuevo.

## 2. Tesis en español — sin hallazgo

**Dato.** Barrí repositorios iberoamericanos (TDX, UAM, Universidad de Salamanca, UGR) con
consultas de identificación estructural y reordenamiento de candidatos. Lo que hay es química
analítica aplicada: residuos de plaguicidas, cuantificación, validación de métodos. No
encontré ninguna tesis sobre ordenamiento de candidatos a partir de MS/MS. La única tesis
pertinente del barrido, *Machine Learning for Small Molecule Identification* (Aalto), es de la
familia CSI:FingerID, cuyos pesos están entrenados con NIST.

**Inferencia.** La veta de tesis la doy por agotada para este plazo. El trabajo pertinente
está publicado en revistas y preprints, que es donde ya estoy buscando.

## Estado al cierre de la ronda 63

Palancas vivas, todas en manos del hilo de experimentos:

- **F57** (prior de fórmula, msbuddy 2.1) — en cola, compuerta contra C.
- **G58a** (cronómetro de FIORA de MSnLib) — en cola, compuerta contra C.
- **X55** (cruce de polaridad, MS2DeepScore 2) — después de las dos anteriores.
- **S62** (estabilidad por remuestreo) — anotada, no encargada: el hilo argumenta, con razón,
  que los intercambios 1↔2 ya fallaron con cuatro señales distintas y que la propia fuente
  reporta empeoramiento en análogos.
- **L61** (MSnLib en negativo) — documentada, con censo previo como condición.
