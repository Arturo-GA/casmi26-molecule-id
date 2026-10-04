# 04 · Búsqueda en librería y análogos: cómo lo hace NIST

El canal de análogos de este repo (búsqueda con desplazamiento de masa + propagación)
reinventa la **búsqueda híbrida** de NIST. Esta página describe el original con sus
parámetros, lo que NIST midió con él, y lo que aportan los métodos abiertos
posteriores.

Fuente principal: Cooper et al. 2019, *Anal. Chem.* 91, 13924 (texto completo leído).
Etiquetas: **[paper]**, **[foro]**, **[lectura]** (inferencia nuestra, a validar).

## 1. Los tres modos de búsqueda de NIST

Todos siguen los mismos pasos: pre-búsqueda, emparejamiento de picos, producto punto,
factor de coincidencia (MF, escala 0–999) y lista ordenada.

**Identidad.** Solo puede acertar si la librería tiene un espectro del mismo compuesto
con el mismo precursor.

- Pre-búsqueda: precursor dentro de 20 ppm (rara vez devuelve más de 300 espectros).
- Fragmentos: tolerancia de 40 ppm; se excluyen los picos a menos de 1.6 m/z del
  precursor.
- Score: coseno sobre `I^0.5`, sin peso por m/z.
- El MF aplica ajustes empíricos; el más importante **baja la nota cuando coinciden
  pocos picos**.
- Búsqueda "inversa": los picos de la consulta que no coinciden se tratan como
  contaminantes y no penalizan.
- Si la librería contiene isómeros, también dan hits de identidad altos, "y no hay
  forma fácil de saber cuál es el correcto".

**En fuente (in-source).** Para cuando el precursor no coincide con ninguno de la
librería, por fragmentación o aducción en la fuente. Sustituye el filtro de precursor
por una pre-búsqueda contra índices de los **16 fragmentos más abundantes** (por
abundancia y por abundancia ponderada por masa). Devuelve 200–4 500 candidatos. Luego
puntúa igual que la de identidad.

**Híbrida.** No exige coincidencia de precursor y además empareja picos desplazados.

## 2. La búsqueda híbrida, paso a paso

1. `ΔM = masa del precursor de la consulta − masa del precursor de librería`. Puede
   ser negativa. **No se restringe el rango de ΔM.**
2. Pre-búsqueda con tres índices: los dos de la búsqueda en fuente más un índice de
   **pérdidas neutras** de los fragmentos más abundantes. Devuelve 300–3 000 candidatos.
3. Se crea un espectro de librería desplazado sumando ΔM a cada fragmento (se asume
   carga 1). Un fragmento de la consulta coincide con el desplazado si tiene la misma
   pérdida neutra que el pico de librería.
4. Se comparan con la consulta el espectro original y el desplazado, por separado, y
   se unen las listas de coincidencias.
5. Se construye el **espectro híbrido de librería**:
   - un pico que coincide solo tras desplazarlo se reemplaza por su versión desplazada;
   - un pico que coincide antes **y** después se duplica, y su abundancia **se reparte
     entre los dos**.
6. Coseno y MF entre el espectro híbrido y la consulta. Como el número de picos
   emparejados no puede bajar, el MF híbrido es ≥ el original.

Diferencia con el coseno modificado de las redes moleculares: allí un pico que
coincide de las dos formas se asigna en exclusiva a la que da mejor coseno. NIST
muestra casos donde ese todo-o-nada es inapropiado: cuando la parte que difiere se
pierde como una unidad, el mismo pico de librería explica a la vez un fragmento sin
desplazar y otro desplazado.

Diferencia con este repo: hoy se toma `max(directa, desplazada)` por espectro (IDEAS
#2). Ni siquiera llega al emparejamiento pico a pico; el reparto de abundancia es el
paso siguiente.

## 3. Cuándo funciona: cognados

Un **cognado** es un compuesto de la librería cuya diferencia con la consulta está
confinada a una sola región de la molécula y no altera cómo se fragmenta. Entonces:

- los fragmentos que perdieron la parte distinta coinciden directo;
- los que la conservan coinciden desplazados por ΔM;
- asignar qué picos se desplazan **localiza la modificación** en la molécula.

Funciona sin ser cognado estricto cuando las diferencias están en una región que no se
fragmenta a esa energía (ejemplo del paper: neohesperidina frente a isovitexina).

ΔM no tiene por qué ser una especie estable; su fórmula puede tener subíndices
negativos. Desamidación: `H₋₁N₋₁O` = 0.9840. NIST recomienda tablas de ΔM por clase
química para ponerle nombre a la diferencia.

## 4. Lo que NIST midió (análisis con el compuesto excluido)

Cada espectro de alta resolución de NIST17 se buscó contra el resto de la librería,
quitando todos los espectros de compuestos con la misma conectividad. Hasta 100 hits
por consulta; ~30 de media tras quedarse con el mejor espectro por compuesto. Las
cifras de abajo son de consultas `[M+H]+` en trampa de iones y en celda de colisión a
~20 eV, las condiciones donde el método rinde mejor.

- Con umbral MF ≥ 600: 84 % de las consultas tuvo al menos un hit; **85 % de los hits
  era de la misma clase química** que la consulta; 12 hits por consulta de media.
- 93.4 % de los hits debía su posición a picos desplazados; solo 2.4 % era de tipo
  "en fuente" y 4.2 % de identidad (casi todos isómeros).
- El mejor hit híbrido de cada lista era de la clase correcta el **93 %** de las veces.
- Buscar contra toda la librería en vez de contra la pre-búsqueda dio una mejora
  despreciable (probado en esfingolípidos y glicerofosfolípidos): para análogos no
  hace falta una lista exhaustiva, basta una representativa.

Por clase (celda de colisión, 20 eV):

| Clase | % consultas con hits | % hits de la misma clase |
|---|---|---|
| carnitinas | 97 | 99+ |
| aminoácidos | 87 | 92 |
| nucleósidos | 76 | 94 |
| glicerofosfolípidos | 74 | 91 |
| esteroides | 89 | 87 |
| **flavonoides** | 87 | 82 |
| esfingolípidos | 88 | 74 |
| hexurónidos (glucurónidos) | 74 | 74 |
| glicerolípidos | 84 | 53 |

Tres observaciones del paper que son reglas:

1. **La energía importa.** A energías altas los fragmentos son pequeños y coinciden
   directamente con picos de compuestos sin relación: listas más largas y hits de peor
   nota. A baja energía los fragmentos son grandes y conservan la parte modificada,
   así que coinciden desplazados. "La búsqueda híbrida funciona mejor a energías
   bajas."
2. **Los conjugados fallan.** La clase con peor tasa son los glucurónidos: lo único
   que tienen en común es el ácido glucurónico, que se pierde como neutro y deja iones
   de aglicones sin relación entre sí. Los mejores hits son compuestos parecidos al
   *aglicón*, no a la molécula.
3. **No quedarse con el primer hit.** "Es un desperdicio considerar solo el mejor":
   la información estructural está repartida por la lista.

Ejemplo de flavonoides: isovitexina (6-C-glucósido) a 19 eV. El mejor hit fue
isoorientina, que tiene un oxígeno más. Sin desplazar coincidían dos picos menores y
el MF era 0; desplazando −15.9949 coincidieron 15 picos y el MF subió a 990. Los
O-glicósidos pierden el azúcar entero; los C-glicósidos fragmentan el propio azúcar.
Vitexina, el isómero 8-C, dio hit de **identidad**: los isómeros de posición comparten
fragmentos y solo cambian las abundancias relativas.

## 5. Qué añade la literatura abierta

**Coseno modificado frente a pérdidas neutras** (Bittremieux et al. 2022) **[paper]**.
Sobre 10 millones de pares de espectros de moléculas pequeñas, el coseno modificado
superó al emparejamiento por pérdidas neutras y al coseno simple en todos los casos.
El rendimiento depende de dónde está la modificación, de qué tipo es y de la clase
química. Las pérdidas neutras solas no sustituyen a los fragmentos: se suman.

**Entropía espectral** (Li et al. 2021; Li & Fiehn 2023) **[paper]**. Mejor que 42
alternativas para identidad sobre 434 287 espectros de NIST20, y robusta al ruido
añadido. Detalles en [03](03-preprocesamiento-espectros.md).

**MS2Query** (de Jonge et al. 2023) **[paper]**. Búsqueda de análogos con ranker.
Preselecciona 2 000 espectros por embedding, **sin filtro de precursor**, y reordena
con un random forest de cinco features: Spec2Vec, m/z del precursor de la consulta,
diferencia de m/z, **el promedio ponderado del score sobre las 10 moléculas de
librería químicamente más parecidas al candidato**, y el Tanimoto medio de esas 10.
La cuarta es la que más aporta. Principio: si una molécula de librería es buen análogo
de la consulta, sus vecinas químicas también deberían puntuar alto. Encuentra análogos
fiables para el 35 % de los espectros con Tanimoto medio 0.63.

Para nosotros **[lectura]**: la propagación actual es `max_a sim(a)^p · Tanimoto`. El
máximo es frágil ante un único análogo espurio. Añadir como feature la **media sobre
los k vecinos estructurales** del candidato que tienen espectro mide lo mismo que la
feature fuerte de MS2Query: consistencia de vecindario.

**Librería de sospechosos** (Bittremieux et al. 2023) **[paper]**. 87 916 espectros
propagados desde vecinos anotados en redes moleculares.

- Criterio de propagación: coseno ≥ 0.8, **≥ 6 picos emparejados**, precursor a 20 ppm.
- Descartaron los sospechosos cuyo ΔM aparecía **menos de 10 veces**: una modificación
  real se repite en moléculas distintas; un ΔM raro suele ser un emparejamiento
  espurio.
- ΔM más frecuentes, en orden: ±2.016 (H₂), ±28.031 (C₂H₄), ±14.016 (CH₂), ±18.011
  (H₂O), ±15.995 (O). De 1 350 ΔM frecuentes, 852 siguen sin explicación.
- Dos ΔM nominales iguales pueden ser química distinta: −79.966 (fosfato) y −79.957
  (sulfato).

**ModiFinder** (Shahneh et al. 2024) **[paper]**. Usa los picos desplazados del
alineamiento entre un compuesto conocido y su análogo desconocido para puntuar, átomo
por átomo, dónde está la modificación. Es la versión automática de "asignar los picos
desplazados localiza la diferencia".

Para nosotros **[lectura]**: es un separador de isómeros para candidatos que son
derivados de un análogo. Si los picos desplazados corresponden a fragmentos del anillo
B, el candidato con el hidroxilo extra en el anillo A es peor que el que lo tiene en
el B, aunque el Tanimoto los vea iguales.

**Pérdidas neutras hipotéticas** (Xing et al. 2020) **[paper]**. Diferencias de masa
entre *pares de fragmentos* del mismo espectro. No dependen del precursor, así que
sirven cuando el aducto o el precursor son dudosos, y describen el núcleo de la
estructura.

**Embeddings aprendidos** (Spec2Vec, MS2DeepScore, DreaMS) **[paper]**. Correlacionan
mejor con la similitud estructural que el coseno. Pero ojo con la medición del foro:
DreaMS separa "mismo compuesto / misma fórmula" con AUC 0.88 en general y aun así no
distingue la respuesta de su bloqueador (20 de 42 pares). Sirven para encontrar
vecinos, no para desempatar isómeros.

**Red de identidad iónica** (Schmid et al. 2021) **[paper]**. Distintos aductos de la
misma molécula fragmentan distinto y quedan desconectados en una red. Aquí el
`molecule_id` ya los agrupa: usar esa agrupación para combinar evidencia entre aductos.

## 6. Fragmentos en fuente del test

Tres de los diez aductos del test son fragmentos en fuente: `[M-H2O+H]+`,
`[M-2H2O+H]+`, `[M-H2O-H]-`. NIST los trata como precursores propios: su librería
incluye MS2 de iones formados en la fuente y espectros MS3/MS4 (Yang et al. 2017)
**[paper]**.

Para nosotros **[lectura]**: el MS2 de `[M-H2O+H]+` es, aproximadamente, lo que se
obtendría al fragmentar el ion `[M+H-H2O]+` que aparece dentro del MS2 de `[M+H]+`.
Dos consecuencias:

- Para estas consultas, buscar en la librería **sin filtro de precursor** contra
  espectros `[M+H]+` de la misma molécula y de análogos (modo "en fuente" de NIST): los
  fragmentos por debajo de `M+H−H2O` deberían coincidir directamente.
- ΔM entre consulta y librería se calcula sobre la **masa neutra**, no sobre el m/z
  del precursor, o el aducto contamina el desplazamiento.

## Reglas

- **B1.** Implementar el emparejamiento pico a pico con desplazamiento y **reparto de
  abundancia** cuando un pico coincide directo y desplazado.
- **B2.** No limitar ΔM en la búsqueda; convertir "ΔM está en la lista de
  transformaciones conocidas" en feature ([tablas/delta_masas.csv](tablas/delta_masas.csv)).
- **B3.** Índice de pérdidas neutras para la pre-búsqueda de análogos, además del de
  fragmentos.
- **B4.** Bajar la nota cuando coinciden pocos picos; exigir ≥ 6 picos emparejados
  para considerar fiable un análogo.
- **B5.** Canal de análogos: pesar más la vista de baja energía (20 eV).
- **B6.** Usar toda la lista de análogos (decenas), no solo el mejor; añadir la media
  sobre los vecinos estructurales del candidato además del máximo.
- **B7.** Desconfiar de la evidencia de análogo cuando el espectro está dominado por
  la pérdida de un conjugado (azúcar, glucurónido, sulfato): comparar por el aglicón.
- **B8.** Un hit de identidad con masa neutra igual puede ser un isómero: no anclarlo
  en el puesto 1 sin evidencia que separe isómeros.
- **B9.** Calcular ΔM sobre masa neutra; para aductos en fuente, buscar sin filtro de
  precursor.
- **B10.** Para candidatos derivados de un análogo, usar los picos desplazados para
  localizar la modificación.
