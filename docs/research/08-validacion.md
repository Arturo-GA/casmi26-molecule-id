# 08 · Validación: complemento a VALIDATION.md

El protocolo (clave de identidad, paneles, fugas, ruido) está en
[`../VALIDATION.md`](../VALIDATION.md). Esta página añade cifras que lo respaldan y no
están allí, y cómo mide NIST una búsqueda de análogos, que es un problema distinto del
de medir un ranking.

Etiquetas: **[paper]**, **[LB]**, **[foro]**, **[lectura]** (inferencia nuestra).

## 1. Cuánta fuga deja cada forma de partir

Medido sobre train reteniendo ~1/5 de los espectros (notebook de Dmitrii Gluzdov)
**[foro]**:

| Cómo se parte | Identidades retenidas que también están en train |
|---|---|
| al azar por espectro | 97.7 % |
| por `inchikey14` almacenado | 0.9 % (alias de tautómeros) |
| por identidad del scorer | 0 % |
| por identidad, pero comparten esqueleto Bemis–Murcko con train | 58.2 % |
| por esqueleto | 0 % |

La fila del 58.2 % es la que importa para los modelos: una partición limpia por
identidad deja a más de la mitad de las moléculas retenidas con un pariente de mismo
esqueleto en entrenamiento. Sirve para simular clase 2 (en el test también hay
parientes), pero sobreestima lo que un modelo de huellas hará con esqueletos nuevos.

## 2. Espectros por molécula

El test público promedia 3.03 espectros por molécula; los holdouts de un equipo, 4.34 y
4.99 **[foro]** (hilo [742055](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/742055)).

- Una feature de agregación midió +0.019 con sus conteos y **+0.0065 ± 0.0033** al
  remuestrear a los conteos del test.
- Un solo remuestreo vale ±0.011: promediar cinco o más.
- Al limitar k a los espectros que la molécula realmente tiene, la media realizada
  queda por debajo del objetivo (2.5 buscando 3.03): reportar la media realizada.
- No mezclar escalas: aplicar a un número "con conteos igualados" una conversión CV→LB
  ajustada con conteos completos subestimó un envío 4×.

Otro desajuste del mismo tipo: solo 1 184 filas timsTOF de train no son de
`enveda-180`, y pertenecen a las 250 estructuras de `enveda-np-examples`. "Validar en
timsTOF" es, en la práctica, validar en química tipo fármaco.

## 3. Cómo mide NIST una búsqueda de análogos

El análisis de "compuesto de consulta excluido" de Cooper et al. 2019 **[paper]** es
el diseño de referencia para evaluar el canal de análogos por separado del ranking:

- se quitan de la librería **todos** los espectros de los compuestos con la misma
  conectividad que la consulta, no solo el espectro consultado;
- se guardan hasta 100 hits por consulta sin nota mínima, y de cada compuesto solo el
  espectro que mejor puntúa (por eso las listas quedan en ~30);
- NIST insiste en que no es una validación cruzada: no se ajusta un modelo ni se elige
  un umbral;
- y en que **no hay una medida binaria de éxito**: una búsqueda de análogos acierta
  cuando la lista entera es interpretable, no cuando el primer hit es "correcto". Por
  eso reportan tasas de clase y, después, solapamiento de subestructura común.

Para nosotros **[lectura]**: el canal de análogos se puede diagnosticar antes de que
pase por el ranker, con tres números por consulta:

1. fracción de los 10 primeros análogos que comparte esqueleto de Murcko con la
   respuesta;
2. tamaño relativo de la subestructura común de los mejores m de n análogos respecto
   de la respuesta (`HQ` y `C3` de [04](04-busqueda-y-analogos.md), §5);
3. los dos anteriores por energía de la consulta (20, 40, 60 eV, fusionada) y por tipo
   de hit (identidad, en fuente, híbrido).

Si el punto 3 reproduce lo que midió NIST (mejor a baja energía), ya hay una regla de
qué vista usar. Si el punto 2 es alto y aun así la respuesta no queda arriba, el
problema es de ranking dentro del esqueleto, no de búsqueda.

## 4. Particiones más estrictas en la literatura

- **Histogramas de Murcko** (DreaMS) **[paper]**: cuentan los anillos y conectores del
  esqueleto y usan una relación de "subhistograma" relajada para moléculas de 4 anillos
  o más. Motivo declarado: las librerías contienen series de análogos casi idénticos
  que una partición por identidad reparte entre entrenamiento y validación.
- **MCES ≥ 10** (MassSpecGym) y las fugas encontradas al auditar ese benchmark: ver
  [`../PAPERS.md`](../PAPERS.md) §0 y §1.
- **Memorización que parece acierto** (CASMI 2016) **[paper]**: el equipo de
  CSI:FingerID vio que su mejor candidato coincidía con un compuesto de su
  entrenamiento en 67 retos y envió una segunda entrada reentrenada sin ellos para
  medir la generalización.

## 5. Tres trampas más, con su costo

- **Una regla ajustada en un escenario que casi no ocurre.** Promover candidatos de
  PubChem bien documentados subió una validación de 0.519 a 0.718 y bajó el LB de 0.386
  a 0.374 (ver [01](01-estado-competencia.md), §3) **[LB]**.
- **AUC sobre una cohorte seleccionada.** Una feature con 80.3 % de "verdad por encima
  del isómero" movió 4 moléculas de 249 **[foro]**.
- **Controles que no pueden fallar.** Una señal isotópica de cloro con separación de
  100× frente al control tenía 8.5 % de precisión real: el control caía en los huecos
  entre grupos de picos **[foro]**.

## Reglas

Las generales están en `../VALIDATION.md`. Estas son las que añade esta página:

- **V1.** Además de partir por identidad, tener una variante por esqueleto para medir
  los modelos.
- **V2.** Igualar espectros por molécula al test y promediar varios remuestreos antes
  de creer el efecto de una feature de agregación.
- **V3.** Diagnosticar el canal de análogos por separado, con el diseño de NIST
  (excluir toda la conectividad, medir solapamiento de esqueleto por energía).
- **V4.** Todo control debe poder fallar, y toda feature se mide añadida al ranker
  completo, no aislada.
