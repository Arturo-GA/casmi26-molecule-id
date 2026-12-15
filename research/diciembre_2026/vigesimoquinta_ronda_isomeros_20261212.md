# CASMI 2026, ronda 25: por qué contar picos no mueve isómeros, y qué sí (12-dic-2026, ~18:10 UTC)

Resultado nuevo de experimentos: en las 357 limpias, los fragmentos solos no cambian **ningún** primer puesto sobre B; casi todo el efecto de la celda de Codex venía de la popularidad. Esta ronda explica por qué, y propone lo que sí puede mover un primer puesto.

## 1. Por qué contar picos explicados es casi ciego entre isómeros (inferencia con respaldo)

Un fragmentador combinatorio corta enlaces y mira qué masas resultan. Entre dos isómeros de posición **el conjunto de masas alcanzables es casi el mismo**, porque las mismas subestructuras existen en ambos; lo que cambia es qué tan fácil se rompe cada enlace, y eso no aparece en un conteo. Por eso el conteo satura: casi todas las candidatas de igual fórmula "explican" casi todos los picos.

Lo que la literatura dice en la misma dirección:
- El 22 % de primeros puestos de MetFrag se midió contra listas completas de candidatas de ChemSpider, donde la mayoría de las rivales **no** son isómeros de posición del mismo esqueleto. No es un resultado de isómeros.
- GLACIER añade explícitamente un ajuste contrastivo "para distinguir isómeros", es decir, los autores asumen que sin eso no se distinguen, y aun así **no publican ninguna medición específica de isómeros** (ronda 17).
- Una revisión de 2026 reporta que cuatro herramientas de fragmentación in silico dejaron la estructura correcta fuera del top-20 **en los mismos 15 compuestos**, y una auditoría de 2026 mide que los errores de primer puesto se agrupan por molécula con un ICC de 0,74. Es decir: los métodos de fragmentación fallan juntos, en las mismas moléculas.

**Conclusión:** la información que separa isómeros no está en *qué* picos se explican, sino en **las intensidades** y en *qué picos no se pueden explicar*. Lo primero exige un modelo predictivo, que ya tenemos montado (ICEBERG y GLACIER). Lo segundo no lo estamos usando.

## 2. Lo que ya existe en el stack y conviene saber antes de implementar nada

Al revisar el código encontré que las celdas 09 y 12 **ya implementan un reordenador por fragmentos restringido a la misma fórmula**, bastante elaborado:

- Llaman a `frag_rescore.score_molecule` con dos configuraciones, la optimizada y `BASELINE_CFG`, y exigen margen en las dos.
- Agrupan los espectros por **(aducto, energía de colisión / 10)** y exigen que el aspirante gane al líder en al menos el 70 % de esos grupos: `(energy[:,j] > energy[:,lp] + .025).mean() >= .70`.
- Exigen además acuerdo neuronal, votos de procedencia (engine2, pubchem, main) y votos de los simuladores (ice, gl).
- Protegen al líder si `library_max ≥ 0,87` y congelan las candidatas que están en train.
- Su propio reporte se marca como `experimental_unvalidated`, con base `V2_0.468`.

**Inferencia:** la idea de "votar entre energías de colisión" ya está, pero como **acuerdo entre grupos**, no como tendencia. Y esas celdas nunca se validaron contra el panel limpio. Antes de escribir código nuevo, vale medir qué hacen estas dos sobre las 357, porque puede que la palanca ya esté construida y solo mal calibrada.

## 3. Dos señales nuevas, baratas e independientes del ranker

**Z-1, penalizar la intensidad no explicada.** Hoy el puntaje solo premia picos explicados. Nunca castiga que una candidata deje sin explicar un pico grande. La lista de criterios de fiabilidad de la revisión de 2026 nombra expresamente los "iones intensos no explicados" como evidencia diagnóstica. Entre isómeros de posición, el discriminador suele ser **un pico que uno de los dos no puede producir de ninguna forma**.
- Fórmula: por cada espectro, penalización = suma de las intensidades relativas de los picos no explicados, sobre la intensidad total. El puntaje pasa de "cuánto explico" a "cuánto explico menos cuánto dejo sin explicar".
- Costo: cero datos nuevos. Ya se calcula qué picos se explican; falta sumar el complemento.
- Es independiente del ranker actual y de la popularidad, que es lo que contaminó la medición anterior.

**Z-2, tendencia con la energía de colisión, no solo acuerdo.** El test trae de 1 a 16 espectros por molécula con energías distintas. Los isómeros de posición difieren en qué enlace se rompe primero, y eso se ve como una **energía de aparición distinta** para el mismo fragmento.
- Prueba: por cada fragmento explicado, ¿su intensidad crece de forma monótona con la energía mientras el precursor decae? Una candidata que necesita invocar un fragmento cuya intensidad **no** crece con la energía está explicando ruido.
- Respaldo: lo nuevo de ICEBERG 2.0, publicado el 9-dic, es precisamente incorporar la energía de colisión, y su primer puesto subió un 15 %.
- Costo: bajo. Es una correlación de Spearman por fragmento sobre los espectros ya agrupados por energía.
- Es distinta de lo que ya hace la celda 09, que mide acuerdo entre grupos pero no el orden de los grupos.

## 4. Sobre la final B

De lo medido, la celda completa gana 6 y pierde 4, con +0,0086 e intervalo que cruza cero. Es decir: **no está establecida, pero tampoco es negativa, y cambia muchos primeros puestos.** Según el cálculo de la ronda 22, para una segunda final eso es justo lo que se busca: divergencia alta con esperanza no negativa. Con 50 líderes cambiados, el aporte por el máximo de los dos finales es del orden de 0,005, y el criterio de la ronda 22 permite aceptar hasta 0,005 de penalización esperada.

**Mi recomendación sobre B:** si Z-1 o la calibración de las celdas 09 y 12 dejan la celda con más ganados que perdidos y el intervalo aún cruzando cero, **igual sirve como B**, porque el valor viene de la divergencia, no de la significancia. Lo que no serviría es una B con menos ganados que perdidos.

## 5. Lo que descarto para estos dos días

- Entrenar la anotación estadística de MetFrag (Y-5 de la ronda 24). Confirmo que queda fuera.
- Cualquier señal basada en la huella predicha o en distancias de embedding: la ronda 16 trae la medición de que son casi aleatorias como señales de confianza, y coincide con que P-5, P-7 y SpecBridge dieran nulos.
