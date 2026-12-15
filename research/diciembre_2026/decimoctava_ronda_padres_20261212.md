# CASMI 2026, ronda 18: de dónde más pueden salir los padres de los derivados (12-dic-2026, ~05:45 UTC)

Esta ronda tiene una medición propia, no solo lectura de papers.

## 1. De dónde toma hoy el stack los padres (dato, leído en el código)

- **Canal de análogos, celda 33:** `lib = ac.library_from_parquet(train.parquet)`, luego `nb = ac.neighbours(lib, q)` y `cands = ac.generate_candidates(lib, nb)`. Los padres salen **solo de la biblioteca de train**.
- **VT:** según la divulgación de su autor, sus padres son el pool público, es decir train, COCONUT y LOTUS.
- **N-1c, celda 02:** ya construye una **red molecular dentro del test**, con coseno modificado y umbral `N1C_TAU = 0.60`, y la usa con peso `N1C_LAM = 0.35`. Pero solo para **reordenar** candidatas por consenso de la red.
- **D-L1:** sus anclas vienen de train, `N1C_DL1_LIB_K = 5`.

**Hueco, y es preciso:** la red dentro del test ya existe y está calculada, pero **ninguna etapa usa una consulta del test ya anotada como padre para generar un derivado**. Los padres siempre vienen de fuera.

Por qué eso importa justamente para la clase 3: si 17 congéneres de *Paulownia* no están en ningún catálogo, la biblioteca de train no tiene un padre cercano para ninguno. Pero **los otros congéneres sí están, dentro del mismo archivo de test**. Es el mecanismo de anclaje de BAM (ronda 13), que usa un vecino anotado de la red molecular, trasladado a los datos de la propia competencia.

## 2. Medición propia: ¿existe ese hermano anotado? (dato)

Script: `/tmp/r18/sib.py`, sobre `exp03/panel/labels.json` y `exp03/base531/results/baseline_submission.csv`. Para cada fallo final busco otro miembro del panel cuya diferencia de masa coincida, con 0,01 Da de tolerancia, con una combinación de hasta dos transformaciones conocidas con signo (OH, CH2, H2, hexosa, pentosa, desoxihexosa, acetilo, prenilo, geranilo, malonilo, CO, H2O, SO3, GlcA), y con MCS ≥ 0,85 de los átomos del más pequeño.

**Panel Rypar, 43 consultas, 22 fallos finales, 8 aciertos en primer puesto:**

| Resultado | Cuenta |
|---|---:|
| fallos con al menos un hermano a ≤ 2 ediciones y MCS ≥ 0,85 | **21 / 22** |
| fallos con un hermano así **que el stack ya pone en el puesto 1** | **11 / 22** |

Ejemplos concretos:
- *3'-O-metil-5'-hidroxidiplacol*: tiene **diplacol en el puesto 1**, a una edición de OH+CH2, y otro hermano también en puesto 1 a una sola OH.
- *mimulona F*: hermano en puesto 1 a una sola edición de OH. Es una de las tres que el VT ya fabricaba y el corte de 8 descartaba.
- *paucatalinona I*: mimulona B en puesto 1, a Ac+H2O.
- *tomentodiplacona G*: hermano en puesto 1 a Ac+H2O.

**Inferencia.** La mitad de los fallos de este panel tiene, dentro del mismo archivo de test, un padre correcto, estructuralmente cercano y consistente en masa, que el stack ya identifica bien y que **hoy no se usa para nada**. Eso es una fuente de padres que no cuesta ningún dato externo y no toca ninguna regla.

**Límites, y hay que decirlos:**
- Rypar tiene 36 de 43 consultas de *Paulownia tomentosa*. La densidad de hermanos es anormalmente alta. **El 11/22 no se extrapola** al test oculto, que son ~400 moléculas de extractos cuya composición no conozco.
- Mi filtro es retrospectivo: dice que el padre existe, no que un generador produzca la verdad a partir de él entre una cantidad manejable de productos. Que 21 de 22 tengan hermano muestra que el filtro es permisivo; la cifra que vale es la de 11.
- En ejecución no sabemos qué líderes son correctos. Por eso U-1 **depende de la puerta R-2** de la ronda 16: el ancla tiene que ser un líder de alta confianza o con coincidencia de biblioteca.

## 3. Propuesta medible

**U-1, generación anclada dentro del test.**

- **Qué:** para cada consulta sin coincidencia de biblioteca, tomar como padres los líderes de **otras consultas del test** que cumplan las tres condiciones a la vez:
  1. el líder del padre pasa la puerta R-2, o tiene `library_max ≥ 0,80`, que la celda 33 ya calcula;
  2. hay arista en la red de N-1c, que ya está calculada con coseno modificado ≥ 0,60;
  3. la diferencia de masas coincide con una transformación conocida de hasta dos pasos.
  Aplicar la edición al padre y meter los productos al mismo canal de puntuación y de inserción que ya usa el VT.
- **Medición:** en Rypar y en el panel enmascarado, informando dos cosas por separado: cuántas verdades entran que antes no entraban, y cuántas consultas que estaban bien se dañan.
- **Criterio de éxito:** al menos tres verdades nuevas en el top-25 de Rypar, y daño menor al 5 % de las consultas que ya estaban correctas. Con el criterio del trabajo de auditoría de la ronda 16, un daño del 10 % ya es demasiado.
- **Costo:** medio-bajo. Las tres piezas existen: la red de N-1c, `library_max` y `analog_gen`. Lo que hay que escribir es el bucle que las une.
- **Riesgo principal:** propagación de error. Si el ancla es incorrecta, todos sus derivados son incorrectos y entran a varias listas. La puerta de la condición 1 es lo que lo contiene, y por eso no recomiendo correr U-1 antes de tener R-2 medida.

**Nota de secuencia:** R-2 es ahora la pieza que habilita dos propuestas distintas, R-1 y U-1. Eso la sube de prioridad frente a T-1.
