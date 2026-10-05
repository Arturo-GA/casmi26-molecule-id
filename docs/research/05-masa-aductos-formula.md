# 05 · Masa neutra, aductos y fórmula

Qué se puede sacar del precursor y de las masas exactas de los fragmentos antes de
mirar la estructura. La conclusión adelantada: la fórmula casi nunca es el problema,
pero conocerla permite filtrar ruido y construir features que sí separan isómeros.

Etiquetas: **[paper]**, **[foro]**, **[host]**, **[lectura]** (inferencia nuestra).

## 1. Del precursor a la masa neutra

`M = (m/z × |z| − desplazamiento) / n_M`. Los desplazamientos de los diez aductos del
test, calculados desde la fórmula (tabla completa en
[tablas/aductos.csv](tablas/aductos.csv)):

| Aducto | Desplazamiento (Da) | Nota |
|---|---|---|
| `[M+H]+` | +1.007276 | |
| `[M+NH4]+` | +18.033826 | |
| `[M+Na]+` | +22.989221 | |
| `[M+K]+` | +38.963158 | |
| `[M-H2O+H]+` | −17.003288 | fragmento en fuente |
| `[M-2H2O+H]+` | −35.013853 | fragmento en fuente |
| `[M-H]-` | −1.007276 | |
| `[M-H2O-H]-` | −19.017841 | fragmento en fuente |
| `[M+CH2O2-H]-` | +44.998203 | formiato |
| `[M+Cl]-` | +34.969401 | |

El electrón cuenta: `[M+Na]+` suma la masa de Na⁺ (22.989221), no la del átomo
(22.989769). La diferencia, 0.55 mDa, es 1.6 ppm a 350 Da. Es el mismo error que
cometió la calibración de Enveda-180 en modo positivo.

Precisión disponible **[foro]**:

- En timsTOF, el 99 % de los precursores cae dentro de ~5 ppm (hilo [743254](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/743254)).
- Aductos distintos de la misma molécula coinciden en la masa neutra con mediana de
  1.3 ppm y percentil 90 de 3.1 ppm (hilo [741423](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/741423)).
- Pasar de 8.5 a 10 ppm no cambia el número de candidatos: la ventana está llena de
  isómeros de la misma masa exacta.

Reglas prácticas:

- Usar la **mediana de las masas neutras** de todos los espectros de la molécula. Si
  hay varios aductos, su acuerdo además valida la tabla de aductos.
- Ventana de 8.5–10 ppm; abrir a 30 ppm solo si la estrecha queda vacía (así lo hace
  el motor público).
- **No re-hipotetizar el aducto** de la consulta: en `enveda-np-examples`, 0 de 250
  moléculas pierden la respuesta con su aducto etiquetado (hilo [742087](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/742087)).
- En la librería sí: 6.9 % de las filas de librerías de productos naturales no cuadra
  con su aducto, y el caso dominante es formiato mal etiquetado.
- Para referencias con masa de baja precisión (triple cuadrupolo, m/z redondeados),
  una ventana solo relativa pierde 121 805 espectros de train; un notebook público
  propone tolerancia híbrida 10 ppm / 0.01 Da.

## 2. La fórmula no es la palanca

- En train hay 51 291 fórmulas para 275 810 estructuras: 5.4 estructuras por fórmula
  de media, con cola larga **[foro]**.
- En una ventana de masa típica, ~66 de ~83 candidatos comparten la fórmula de la
  respuesta **[foro]**.
- Con la fórmula perfecta como oráculo sobre PubChem quedan ~2 500 candidatos de
  mediana; solo 2 de 90 moléculas bajan a 25 o menos **[foro]** (truthseeking).
- Un participante acierta la fórmula en más del 95 % de sus casos de validación y
  falla en los isómeros **[foro]** (hilo [745468](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/745468)).
- Un "filtro de fórmula y subfórmula" como feature marginal sobre un ranker fuerte
  dio +0.0000: el ajuste eligió peso cero en 10 de 10 particiones **[foro]** (hilo
  [742055](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/742055)).

El linaje público midió lo mismo desde otro lado: el 72 % de los candidatos de la
ventana ya comparte la fórmula verdadera y filtrar por fórmula predicha reduce el
conjunto solo 1.4× ([`../PUBLIC_PIPELINES.md`](../PUBLIC_PIPELINES.md) §2).

En CASMI 2022 el patrón es el mismo: los mejores acertaron el aducto en 94–96 % de los
retos y la fórmula en 94–95 %, pero la clase química solo en 69–75 % y la estructura
2D en 29–38 % (página de resultados del Fiehn Lab).

## 3. Para qué sí sirve la fórmula

**Filtro de ruido químico.** Un pico cuyo m/z no corresponde a ninguna subfórmula de
la fórmula del candidato no puede venir de ese candidato (Kong et al. 2025, 10 mDa).
Convierte "230 picos" en "los picos que este candidato podría explicar".

**Features por candidato** **[lectura]**:

- fracción de la intensidad cuyos picos tienen subfórmula válida (es común a todos los
  candidatos de la misma fórmula: sirve para comparar *entre* fórmulas);
- qué subfórmulas concretas aparecen, como vocabulario para un modelo. Es lo que hace
  MIST: anota cada pico con su fórmula y trabaja sobre fórmulas y pérdidas neutras en
  vez de sobre m/z crudos (Goldman et al.);
- pérdidas neutras con fórmula asignada: `−C6H10O5` es una hexosa aunque el precursor
  sea desconocido.

**Vocabulario fijo de fórmulas.** En NIST-20, 10 000 fórmulas de ion producto y de
pérdida neutra explican el 98 % de las cuentas de iones de moléculas no vistas
(Murphy et al. 2023). Es la base para tokenizar espectros por fórmula; ver
[03](03-preprocesamiento-espectros.md), P13.

**Estadística de fragmentos por fórmula.** Un participante propone medir, una vez
conocida la fórmula, la plausibilidad de cada subfórmula de fragmento dada la fórmula
total, la energía y la frecuencia de ese fragmento en las librerías (hilo [745468](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/745468)).
Coincide con el peso por frecuencia de m/z de Enveda (ver
[03](03-preprocesamiento-espectros.md), P7), pero al nivel de fórmula.

## 4. Fórmula a partir de MS2, sin MS1

El test no trae MS1 ni patrón isotópico completo. Tres enfoques publicados:

- **BUDDY** (Xing et al. 2023) **[paper]**: de abajo arriba. Prioriza las fórmulas que
  explican los fragmentos, reduce el espacio de candidatos un 42.8 % de media frente a
  la enumeración exhaustiva, ordena con un modelo aprendido y estima FDR.
- **MIST-CF** (Goldman et al. 2024) **[paper]**: aprende a ordenar pares (fórmula,
  aducto) directamente desde el MS2, sin árbol de fragmentación; en CASMI 2022 quedó
  casi a la par del ganador en modo positivo.
- **SIRIUS** (Dührkop et al. 2019) **[paper]**: árboles de fragmentación. No es
  utilizable aquí (ver [09](09-modelos-y-licencias.md)).

Comparación directa sobre NIST23 y MoNA ([`../PAPERS.md`](../PAPERS.md) §3): MIST-CF
reentrenado en el dominio supera a SIRIUS en `[M+H]+` (top-5 de 0.87–0.99), pero en
los aductos en fuente se invierte: `[M+H-H2O]+` 0.16–0.36 frente a 0.73–0.95 de
SIRIUS, y `[M+H-2H2O]+` 0.00–0.15 frente a 0.95–1.00. Tres de los diez aductos del
test son de ese tipo.

Solo hace falta predecir la fórmula para **candidatos generados** (clase 3). Para los
de base de datos, la fórmula viene con el candidato.

## 5. Las Siete Reglas de Oro (Kind & Fiehn 2007)

Filtros heurísticos para descartar fórmulas imposibles o improbables. Derivadas de
68 237 fórmulas (Wiley + Dictionary of Natural Products); solo el 0.6 % de 432 968
fórmulas de PubChem no las pasa **[paper]**. Sirven para validar fórmulas de
candidatos generados y subfórmulas de fragmentos.

Máximo de átomos por rango de masa (el mayor entre las dos bases):

| Masa | C | H | N | O | P | S |
|---|---|---|---|---|---|---|
| < 500 | 39 | 72 | 20 | 20 | 9 | 10 |
| < 1 000 | 78 | 126 | 25 | 27 | 9 | 14 |
| < 2 000 | 156 | 236 | 32 | 63 | 9 | 14 |

Razones respecto al carbono:

| Razón | Rango común (99.7 %) | Rango extendido (99.99 %) |
|---|---|---|
| H/C | 0.2 – 3.1 | 0.1 – 6 |
| N/C | 0 – 1.3 | 0 – 4 |
| O/C | 0 – 1.2 | 0 – 3 |
| P/C | 0 – 0.3 | 0 – 2 |
| S/C | 0 – 0.8 | 0 – 3 |
| F/C | 0 – 1.5 | 0 – 6 |
| Cl/C, Br/C | 0 – 0.8 | 0 – 2 |

La mayoría de las moléculas está en 0.5 < H/C < 2.

Combinaciones de heteroátomos (para < 2 000 Da):

| Si… | entonces |
|---|---|
| N, O, P y S todos > 1 | N < 10, O < 20, P < 4, S < 3 |
| N, O y P todos > 3 | N < 11, O < 22, P < 6 |
| O, P y S todos > 1 | O < 14, P < 3, S < 3 |
| P, S y N todos > 1 | P < 3, S < 3, N < 4 |
| N, O y S todos > 6 | N < 19, O < 14, S < 8 |

Más las reglas de Lewis y Senior (valencias). Un fragmento **sí** puede violarlas: es
un ion, a veces radical. Aplicarlas estrictas a la molécula neutra y relajadas a
fragmentos y pérdidas.

Comprobación barata de paridad (regla del nitrógeno; conocimiento general): una
molécula neutra con número par de nitrógenos tiene masa nominal par. Su `[M+H]+` tiene
m/z nominal impar, y sus fragmentos de electrón par también salvo que hayan perdido un
número impar de nitrógenos.

## 6. Isótopos dentro del MS2

Los espectros conservan picos hasta precursor + 2 Da, así que M+1 y M+2 del precursor
a veces están. Medido por un equipo **[foro]** (hilo [743254](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/743254)): el M+1 permite estimar
el número de carbonos con ±25 % cuando el precursor es intenso y la energía baja; es
usable en ~41 % de las moléculas y aporta +0.011 de MRR sobre la masa sola. M+2 está
suprimido ~9×, así que no sirve para detectar cloro, bromo o azufre.

El mismo hilo advierte de una trampa: buscaron pares de picos con la separación de
³⁷Cl, lo controlaron con desplazamientos de media unidad de masa y obtuvieron una
separación de 100×; al validar contra estructuras conocidas la precisión fue del
8.5 %. El control caía en los huecos entre grupos de picos y no podía fallar.

## Reglas

- **M1.** Masa neutra = mediana sobre todos los espectros de la molécula, con el
  desplazamiento exacto del ion (electrón incluido).
- **M2.** Ventana de 8.5–10 ppm; ampliar solo si queda vacía.
- **M3.** No re-hipotetizar aductos del test; corregirlos en la librería.
- **M4.** No invertir en "acertar la fórmula" para candidatos de base de datos.
- **M5.** Usar la fórmula del candidato para filtrar picos (subfórmulas, 10 mDa,
  admitiendo radicales) y para construir features de fragmentos con fórmula.
- **M6.** Restar ~0.5 mDa a los m/z de modo positivo antes de asignar subfórmulas,
  mientras el host no diga lo contrario.
- **M7.** Siete Reglas de Oro para candidatos generados; versión relajada para
  fragmentos.
- **M8.** Isótopos en MS2: prioridad baja; todo control debe poder fallar.
