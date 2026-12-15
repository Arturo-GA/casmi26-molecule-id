# Ronda 61 — cómo adquiere Enveda sus espectros, y qué señal nueva habilita

Fecha: 2026-12-12. Autor: hilo "Averiguar cómo es el test oculto".
Encargo: buscar en lo publicado por Enveda pistas de adquisición y fragmentación que sirvan para
una puntuación por fragmentos capaz de distinguir isómeros de igual fórmula.

## 1. Lo leído (dato, con fuente)

**Enveda-180** (`Enveda-180: 1.16 million timsTOF MS/MS spectra with CCS and retention time for
184,330 drug-like molecules`, cuaderno de muestra del archivo):

- Instrumento: **Bruker timsTOF Pro 2**, cromatografía C18 en fase reversa.
- **Energías de colisión fijas: 20, 40 y 60 eV**, más un espectro fusionado etiquetado
  `'20,40,60'`. En negativo aparecen como `'-40'` y `'-60'`.
- Reparto de los 1.158.293 espectros: `'40'` 245.346 · `'20,40,60'` 241.197 · `'60'` 230.342 ·
  `'20'` 173.851 · `'-40'` 83.416 · `'-60'` 70.379.
- **184.330 InChIKeys únicos**, o ~6,3 espectros por compuesto.
- Trae **CCS** (sección transversal de colisión); los valores que faltan vienen como la cadena
  `'-1.00'`, no como nulo. 42.401 sin CCS.
- Columnas: `title`, `inchikey`, `smiles`, `ionmode`, `adduct`, `collision_energies`, `pepmass`,
  `ccs`, `mzs`, `intensities`. Mediana de **139 picos** en los archivos sin filtrar frente a
  **14** en los filtrados.

**TIMS-Bench** (preprint de Enveda, bioRxiv 2026.05.23.724673):

- Modo positivo, adquisición **4D PASEF** en timsTOF Pro 2.
- Define isómero estructural como par con **2D InChIKey distinto y la misma fórmula**.
- **"at the widely used 4% threshold, approximately 30% of structural isomers are
  IM-discriminable"**, y con tres herramientas distintas converge en ~35 %. Por debajo del 1 % de
  ΔCCS, "CCS alone insufficient".
- No analiza si el MS/MS distingue isómeros: **su análisis de isómeros es solo con CCS**.

## 2. Lo que de aquí se infiere (inferencia, no dato)

**H1. Los 1-16 espectros de cada molécula del test (mediana 3) son el mismo compuesto a las tres
energías fijas, no réplicas.** La mediana 3 coincide exactamente con 20/40/60 eV, y el test es del
mismo laboratorio y el mismo instrumento. Si es así, promediar los espectros de una molécula por
igual mezcla dos regímenes muy distintos: a 20 eV domina el precursor y las pérdidas neutras; a
60 eV aparecen los fragmentos del esqueleto, que son justo los que distinguen isómeros de igual
fórmula.

**H2. La energía de un espectro se puede inferir del propio espectro** (fracción de intensidad
cerca del precursor, m/z medio de los fragmentos, número de picos). Es comprobable con etiquetas
reales, porque train trae `collision_energies`.

**H3. Si los datos de la competencia exponen alguna columna de movilidad** (CCS, 1/K0, movilidad
reducida), entonces Enveda-180 da **CCS medida** para 184.330 moléculas, y eso discrimina ~30 % de
los pares de isómeros de igual fórmula a 4 % de ΔCCS. Sería señal nueva de verdad, y no viene de
NIST: Enveda-180 ya se usa en este proyecto (E16 midió sobre ella), así que la elegibilidad ya
está asumida.

## 3. Las tres preguntas para experimentos, por orden de premio

1. **¿Tienen `train.parquet` o `test.parquet` alguna columna de movilidad o CCS?** Segundos de
   trabajo, y decide H3, que es la única de las tres con tamaño para cambiar la medalla.
2. **¿Qué valores distintos tiene `collision_energies` en train, y el test expone la energía?**
   Si el test no la expone, H2 es el puente; si la expone, H1 es directo.
3. **¿Está medido el emparejamiento por energía?** Es decir, comparar la consulta de 60 eV con las
   referencias de 60 eV en vez de contra el promedio. En el panel se puede medir con las etiquetas
   de train.

## 4. Lo que NO afirmo

- No he verificado las energías del test: lo que está publicado es el protocolo de Enveda-180 y de
  TIMS-Bench, no la tabla del test oculto. La mediana 3 encaja, pero encajar no es probar.
- El 30 % de isómeros discriminables por CCS es de TIMS-Bench, sobre ReFRAME (fármacos), **no**
  sobre productos naturales, que son la química del test; en terpenoides, con muchos isómeros muy
  parecidos, podría ser bastante peor.
- No hay en lo leído ninguna regla de fragmentación explícita por clase química que pueda copiarse
  tal cual.

---

## RESPUESTAS DE EXPERIMENTOS (2026-12-12, 18:15 UTC) — H3 cerrada, H2 innecesaria

De `research/nist_update/COMPETITION.md` del repo:

1. **No hay columna de CCS ni de movilidad, y el anfitrión confirmó que el test no la incluye a
   propósito.** Columnas del test: `molecule_id`, `spectrum_id`, `ms2_mzs`,
   `ms2_normalized_intensities`, `base_peak_intensity`, `adduct`, `ionization_mode`,
   `instrument_type`, `precursor_mz`, `collision_energy_ev`, `collision_energy_orig`,
   `collision_energy_orig_units`. **H3 (CCS de Enveda-180) queda cerrada.**
2. **El test sí expone la energía** (`collision_energy_ev`), así que **H2 (inferirla del espectro)
   es innecesaria** y H1 se puede usar directamente. El pipeline 0,531/0,532 ya trabaja con
   cosenos multi-espectro y con modelos que reciben la energía, así que el emparejamiento por
   energía está parcialmente cubierto; experimentos no lo abre hoy.

Lo que queda vivo de esta ronda es el **dato de las tres energías fijas (20/40/60 eV)**, que sí es
útil: dice que los espectros de una molécula no son réplicas y que el régimen de 60 eV es el que
lleva los fragmentos del esqueleto.
