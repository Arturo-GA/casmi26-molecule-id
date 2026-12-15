# Reglas derivadas de NIST, como experimentos

[`../BACKLOG.md`](../BACKLOG.md) ya lista los experimentos que salen del foro, de los
notebooks públicos y de la literatura de modelos (E00–E61). Esta página añade los que
salen de la literatura sobre las librerías de NIST y del código de Enveda, numerados
N01–N16 para no chocar, con el mismo formato. Al final, la correspondencia entre las
reglas de esta carpeta y los experimentos que ya existen.

Paneles (C1, C2, ISO): los de [`../VALIDATION.md`](../VALIDATION.md) §2. Todo lo de aquí
es hipótesis hasta medirlo: la evidencia es de otros datos (NIST, GNPS) o de otros
pipelines.

## Bloque N1. El canal de análogos al estilo de NIST

`ARCHITECTURES.md` §3.3 da el canal por saturado: más análogos, ventana más ancha,
consenso suave o normalizar por instrumento no suman. Estos experimentos cambian otra
cosa: cómo se emparejan los picos, qué energía se compara y cómo se lee la lista.

**N01. Emparejamiento pico a pico con reparto de abundancia.** Qué: sustituir
`max(similitud directa, similitud desplazada)` por el espectro híbrido de NIST: cada
pico de librería se empareja directo, desplazado ΔM o de las dos formas, y en ese caso
su abundancia se reparte. Por qué: es el algoritmo con el que NIST obtiene 85 % de hits
de la misma clase y 93 % en el mejor hit; en su ejemplo de flavonoides un análogo pasa
de 0 a 990 ([04](04-busqueda-y-analogos.md) §2 y §4). Medir: C2 solo con análogos
(referencia ajena 0.52) y el diagnóstico de esqueleto de [08](08-validacion.md) §3.
Costo: un núcleo numba nuevo. Riesgo: comprobar antes en `refs/prvsiyan_*` si su
búsqueda ya empareja pico a pico; si lo hace, lo nuevo es solo el reparto.

**N02. Energía del espectro representante.** Qué: elegir el representante de cada
estructura para la búsqueda de análogos por energía baja (la menor disponible, o
≤ 25 eV) en vez de "el de más picos", y lanzar la consulta de 20 eV antes que las de
40 y 60. Por qué: "la búsqueda híbrida funciona mejor a energías bajas" (Cooper 2019 y
ASMS 2020); a energía alta los fragmentos pequeños coinciden con compuestos sin
relación. El espectro con más picos tiende a ser el de mayor energía o el fusionado
(lectura nuestra). Medir: C2 por energía de consulta y de referencia. Riesgo: prvsiyan
midió que tres espectros por estructura rinden peor que uno; aquí se cambia cuál, no
cuántos.

**N03. Subestructura común de la lista más ΔM.** Qué: MCS con umbral de los mejores m
de n análogos (`rdFMCS.FindMCS(..., threshold=m/n)`), una por molécula de consulta;
features por candidato: contiene la MCS, tamaño relativo de la MCS, y si la fórmula que
le sobra respecto de la MCS es una transformación conocida. Por qué: es el método de
NIST para leer la lista entera (ASMS 2020, [04](04-busqueda-y-analogos.md) §5), y ataca
el fallo conocido de la propagación por Tanimoto: premia duplicados de los análogos
cuando la respuesta es un derivado. Medir: ISO y C2. Costo: medio; `FindMCS` necesita
tiempo límite. Riesgo: con análogos de esqueletos distintos la MCS queda diminuta; por
eso se usa el tamaño relativo como feature y no como filtro.

**N04. Nota ajustada y features de lista.** Qué: dar al ranker, por cada hit, el número
de picos emparejados y la diferencia entre el coseno y una nota rebajada cuando son
menos de cuatro; por cada consulta, el margen entre el primer hit y el segundo y el
número de compuestos distintos a menos de 0.05 del mejor. Por qué: así separa NIST
identificación de coincidencia (guía de NIST 20; Stein 1994, citado en Cooper 2019); y
un hit de identidad con la misma masa puede ser un isómero. Medir: C1, mirando los
anclajes falsos. Relación: `ARCHITECTURES.md` §3.7 ya propone el margen para estimar
el nivel del pool.

**N05. Consultas con aducto en fuente.** Qué: para `[M-H2O+H]+`, `[M-2H2O+H]+` y
`[M-H2O-H]-`, añadir una búsqueda sin filtro de precursor contra los espectros
`[M+H]+` / `[M-H]-` (modo "en fuente" de NIST), calcular ΔM sobre masa neutra, y
reportar todos los paneles separados por aducto. Por qué: son 3 de los 10 aductos del
test; NIST los trata como precursores propios (32 % de NIST 20); los modelos entrenados
con `[M+H]+` fallan en ellos ([04](04-busqueda-y-analogos.md) §7). Medir: C1 y C2
restringidos a esos aductos. Relación: la "librería con desplazamiento de aducto" de
megayak en `PUBLIC_PIPELINES.md`.

**N06. ΔM con nombre.** Qué: feature "el ΔM entre consulta y análogo está en la tabla
de transformaciones" ([tablas/delta_masas.csv](tablas/delta_masas.csv)) y, mejor,
"cuántas veces aparece ese ΔM entre pares de train con Tanimoto alto". Por qué: la
librería de sospechosos descartó los ΔM vistos menos de 10 veces por ser emparejamientos
espurios; los cinco más frecuentes son H₂, C₂H₄, CH₂, H₂O y O (Bittremieux 2023).
Medir: C2. Relación: da el orden de transformaciones para E50.

## Bloque N2. Preprocesamiento

**N07. Piso en cuentas absolutas para la consulta.** Qué: además del piso relativo,
descartar picos con menos de c cuentas (`intensidad × base_peak_intensity`), c entre 3
y 10. Por qué: los espectros Enveda son sumas de cuentas crudas sin consenso; con pico
base de 1 000, el 0.1 % es una cuenta ([02](02-conocer-los-datos.md) §1). Medir: C1, C2
e ISO por decil de `base_peak_intensity`. Riesgo: solo aplica a la consulta; en train
falta el campo en el 46 % de las filas.

**N08. Similitud sobre el rango de m/z común.** Qué: comparar consulta y referencia
solo por encima del mayor de sus m/z mínimos, o pasar al ranker la fracción de
intensidad de la consulta que cae fuera del rango de la referencia. Por qué: es el
comportamiento por defecto del buscador de NIST; la trampa de iones corta por debajo de
~1/3 del precursor. Medir: C1 con consulta timsTOF y referencia de otra familia.

**N09. Exponente de intensidad por canal y "no pesar" con pico dominante.** Qué: probar
{1, 0.5, 0.25, regla de entropía} por canal; desactivar el realce de picos pequeños
cuando un pico supera el 70 % de la intensidad. Por qué: el paper de Enveda sobre pesos
(coautor: el host) encuentra que realzar los picos pequeños ayuda en general y
perjudica en espectros de un pico dominante, sobre todo glicósidos; y que los pesos por
m/z de Stein & Scott empeoran la búsqueda MS/MS ([03](03-preprocesamiento-espectros.md),
P7). Relación: prvsiyan ya midió lineal con entropía mejor que raíz. Medir: C1 y C2,
separando los espectros con pico dominante.

**N10. Vocabulario fijo de fórmulas.** Qué: asignar a cada pico de train la subfórmula
más cercana de su molécula, y quedarse con las ~10 000 fórmulas de producto y de
pérdida más frecuentes. Primer número a sacar: qué fracción de la intensidad de los
espectros timsTOF explica ese vocabulario. Por qué: en NIST-20 explica el 98 % (GrAFF-MS,
de Enveda). Usos: tokens para el modelo de huellas, similitud a nivel de fórmula,
pérdidas neutras con nombre. Relación: E27 (limpieza por fórmula del candidato) y los
codificadores por subfórmula de `PAPERS.md` §4. Costo: medio, una vez, fuera de la
corrida.

**N11. Dos filtros de librería más.** Qué: (a) marcar espectros cuya razón nº de picos
/ m/z del precursor esté fuera de los percentiles 10–90 de su energía; (b) para
estructuras con tres fuentes o más, marcar el espectro que no se parece a los demás.
Por qué: (a) es el filtro de Enveda al evaluar GrAFF-MS en GNPS; (b) es la regla de
NIST para encontrar errores entre librerías. Medir: C1, C2 y recall de análogos, como
en E10. Riesgo: quitar de más.

## Bloque N3. Fragmentación y fórmula

**N12. Peso por masa relativa y por rareza en la fragmentación in-silico.** Qué: sobre
E13, pesar cada pico explicado por `(m/z relativo)^α` con α entre 1 y 2, y por el
inverso de la fracción de candidatos del grupo que también lo explican. Por qué: MetFrag
usa α = 1.84; el fragmentador "lite" trata igual un pico de m/z 80 que uno de 300, y
dos isómeros comparten casi todos sus fragmentos pequeños. Medir: ISO. Riesgo: en el
foro, penalizar fragmentos "alcanzables por muchas vías" restó; esto pesa por rareza
entre candidatos, que es otra cosa, pero puede fallar igual.

**N13. Pérdidas neutras con fórmula, solo como evidencia positiva.** Qué: features
"la consulta muestra la pérdida X y el candidato tiene la subestructura que la
produce", para azúcares y acilos ([tablas/perdidas_neutras.csv](tablas/perdidas_neutras.csv)),
con tolerancia ≤ 0.005–0.01 Da. No usar la ausencia de la pérdida. Por qué:
especificidad de 99 % y sensibilidad de 35–86 % sobre NIST11 y MassBank (MS2Analyzer);
pares frecuentes difieren en 0.02 Da (hexosa y cafeoilo). Medir: ISO restringido a
candidatos con y sin la subestructura.

**N14. Siete Reglas de Oro para candidatos generados.** Qué: filtrar por las tablas de
[05](05-masa-aductos-formula.md) §5 las fórmulas de los candidatos de E50 y E51. Por
qué: solo el 0.6 % de las fórmulas de PubChem no las pasa. Costo: horas.

**N15. Intensidades relativas entre energías.** Qué: para candidatos que son isómeros
de posición, comparar cómo cambia la intensidad de los mismos fragmentos de 20 a 40 a
60 eV. Por qué: los isómeros 6-C y 8-C glicosilados comparten fragmentos y difieren en
abundancias (Cooper 2019). Prioridad baja: en el foro una feature de "profundidad por
energía" separó isómeros en una cohorte y movió 4 moléculas de 249.

**N16. Calibración del desfase en modo positivo.** Ya propuesta en
`ARCHITECTURES.md` §3.2 (estimar el desfase dentro de la corrida con los aciertos de
librería). El origen del desfase está identificado en el código de Enveda-180: la
constante de Na usada para los clusters de formiato en positivo
([02](02-conocer-los-datos.md) §1). Importa para N10, N13 y E27.

## Correspondencia con BACKLOG.md

| Regla de esta carpeta | Experimento que ya la cubre |
|---|---|
| Clave del scorer en todo el código (02 D3) | E00 |
| Limpieza de la librería: formiato, dímeros, duplicados (02 D2) | E10; N11 añade dos filtros |
| Ventana de masa y sesgo (05 M1–M2) | E16 |
| MetFrag-lite parsimonioso (06 F4) | E13; N12 añade dos pesos |
| Filtrar picos por subfórmula del candidato (03 P3, 05 M5) | E27 |
| Localizar la modificación con picos desplazados (04 B10) | E26 |
| Simulador de espectro dentro del grupo de fórmula (06 F2–F3) | E21–E24 |
| Negativos de la misma fórmula (06 F7) | E23, E41 |
| Prior de popularidad como término pequeño (07 K1) | E34 |
| Fusión de motores (07 K3) | E60 |
| Compuerta e inserción de candidatos de fuera del pool (07 K4, K7) | E31, E32, E52 |
| Candidatos generados (07 §5) | E50, E51; N14 añade el filtro de fórmula |

## Por dónde empezar

Después del bloque 0 de `BACKLOG.md` (sin paneles no se mide nada):

1. N07 y N08: son una línea de código cada uno y afectan a todos los canales.
2. N01 y N02: rehacer el núcleo del canal que ya existe.
3. N05: tres de diez aductos del test.
4. N03: la apuesta con más base para que los análogos dejen de premiar duplicados.
5. N10: abre el camino a E27 y a un modelo de huellas por fórmulas.
