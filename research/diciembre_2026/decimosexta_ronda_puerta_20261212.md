# CASMI 2026, ronda 16: qué señal publicada sirve para decidir si el líder del catálogo es correcto (12-dic-2026, ~04:55 UTC)

La ronda 15 dejó R-1, la inserción condicional del bloque VT. Esa regla necesita una puerta: una señal que diga "el líder del catálogo probablemente ya es correcto, así que el bloque VT aquí solo estorba". Esta ronda busca qué señal usar, con evidencia publicada en vez de intuición.

## 1. COSMIC, el antecedente directo (Hoffmann et al., *Nat Biotechnol* 2022)

**Dato.** COSMIC pone un puntaje de confianza a cada anotación de CSI:FingerID. Sus rasgos, en orden de peso:
1. el puntaje calibrado del líder,
2. **la diferencia de puntaje entre el líder y el segundo**,
3. el número de candidatas en la ventana,
4. la intensidad total del espectro explicada por el árbol de fragmentación,
5. la cardinalidad de la huella predicha.

El árbol de fragmentación por sí solo y una medida de calidad de huella quedaron con peso cerca de cero. El modelo es un SVM lineal **con el signo de cada rasgo forzado**, calibrado con Platt. Mide AUC 0,82 en CASMI 2016, contra 0,40 a 0,55 de MetFrag, MAGMa+, CFM-ID y CSI:FingerID solos.

**Dato, y es la advertencia importante:** COSMIC **no** detecta de forma fiable que la verdad esté ausente del catálogo. De sus nueve errores de mayor confianza, siete eran justamente casos de verdad ausente. Los autores lo llaman "muy difícil".

**Inferencia.** La puerta hay que usarla en una sola dirección: "el líder es probablemente correcto, entonces manda el bloque VT a la cola". No sirve al revés, como detector de clase 3. Eso encaja con R-1 tal como la propuse, y descarta la variante tentadora de usar la puerta para *disparar* la generación.

Fuente: [PMC8926923](https://pmc.ncbi.nlm.nih.gov/articles/PMC8926923/).

## 2. Qué señal de confianza es la mejor, medido (arXiv 2603.10950, 2026)

**Dato.** Un trabajo de predicción selectiva sobre MassSpecGym compara once señales de confianza con relAURC, donde menos es mejor:

| Señal | hit@1 | hit@5 | hit@20 |
|---|---:|---:|---:|
| **diferencia de puntaje entre los dos primeros** | **0,439** | 0,47 aprox. | — |
| **varianza de rango en el top-K del ensamble** | — | **0,372** | **0,321** |
| probabilidad máxima del líder | 0,525 | 0,426 | 0,359 |
| entropía aleatoria | 0,541 | 0,447 | 0,381 |
| entropía epistémica | 0,80–0,90 | | |
| entropía sobre los 4096 bits de huella | 0,90–0,98 | | |
| k-NN y Mahalanobis en el embedding | 0,89–0,99 | | |

Código en [mkjuergens/Selective-MSMS](https://github.com/mkjuergens/Selective-MSMS).

**Inferencia, y es lo más aprovechable de la ronda:**
- La **diferencia con el segundo** es la mejor señal para acertar en el primer puesto, y es gratis: ya tenemos los puntajes.
- La **varianza de rango entre los modelos de un ensamble** es la mejor para los puestos siguientes, y **también la tenemos gratis**: e160 ya fusiona seis modelos con KEEP1. La dispersión del rango de una candidata entre esos seis es una señal que nadie ha usado y que, según esta medición, es la mejor de todas para el top-5 y el top-20.
- Las señales basadas en la huella o en distancias en el embedding son casi aleatorias. Eso es consistente con que P-5 y P-7 nos salieran nulas, y me ahorra volver por ahí.

## 3. Corroboración independiente de la forma del problema (arXiv 2611.28096, 2026)

**Dato.** Una auditoría de reordenamiento en dos etapas sobre MassSpecGym mide lo siguiente: ampliar la lista corta de 5 a 20 candidatas subió el acierto en primer puesto 1,08 puntos **pero dañó el 10,19 % de las consultas que ya estaban bien**. Al poner una puerta de "soporte", que manda las consultas sin soporte a la rama de 5, el daño bajó a 6,87 % y la ganancia subió a +0,69 sobre la variante de 20.

**Inferencia.** Es exactamente la forma de nuestro problema con el bloque VT: ampliar ayuda a unos pocos y daña a muchos, y una puerta lo arregla. Es evidencia independiente, en otro conjunto de datos y con otro equipo, de que R-1 va en la dirección correcta y de que "ampliar para todos" va en la equivocada.

El mismo trabajo mide que reemplazar el espectro por ceros deja todavía 13,75 % de acierto, es decir que gran parte del rendimiento nominal no viene del espectro. Vale tenerlo presente al leer cualquier cifra nuestra.

## Propuesta medible

**R-2, puerta de confianza del líder, con los rasgos de COSMIC y las dos señales que midió el trabajo de 2026.**

- **Rasgos**, todos ya disponibles en el stack, sin descargas y sin NIST:
  1. diferencia de puntaje entre el líder y el segundo, normalizada;
  2. **varianza del rango del líder entre los seis modelos que e160 ya fusiona**;
  3. tamaño del pool de candidatas de la ventana;
  4. intensidad explicada por ICEBERG o GLACIER para el líder;
  5. si hubo coincidencia de biblioteca, como rasgo binario.
- **Modelo:** regresión logística con el signo de cada rasgo forzado, como hace COSMIC. Nada más complejo: con unos cientos de consultas de panel, un modelo con más capacidad se sobreajusta.
- **Entrenamiento:** una mitad del panel; el umbral se fija ahí y se confirma en la otra mitad.
- **Uso:** es la puerta de R-1. Por encima del umbral, el bloque VT va a la cola con el líder protegido. Por debajo, entra como ahora con el corte subido de 8 a 16.
- **Criterio de éxito:** la puerta sola debe dar AUC > 0,70 al predecir si el líder es correcto, en la mitad de confirmación. Si no llega, R-1 se queda con la regla simple de coincidencia de biblioteca, que ya existe.
- **Costo:** bajo, CPU, minutos. El rasgo 2 es el único que hay que extraer, y requiere guardar los rangos por modelo dentro de e160, que ya los calcula.

**Orden sugerido:** medir primero el rasgo 2 solo, la varianza de rango del ensamble, porque es el que la literatura mide como mejor y el que nadie ha probado. Si esa sola columna separa bien, la puerta completa casi no agrega trabajo.
