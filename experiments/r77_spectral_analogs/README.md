# R77 y R77b · Identificación de productos naturales con espectros de moléculas emparentadas

**Resultado del 11 de noviembre de 2026.** En 32 productos naturales nuevos respecto de R67B y R69, el generador colocó 9 respuestas primeras, 10 entre las tres primeras y 11 entre las 25. Los controles con referencias elegidas por diferencias de masa alcanzaron 5,06 aciertos top 25 de media y un máximo de 8. En 80 identidades de Enveda-180 el mismo generador tuvo cero aciertos. La señal demostrada hasta aquí corresponde al primer panel.

## Qué hizo el método

1. Calculó la masa neutra observada a partir de precursor y aducto. Buscó espectros de otras identidades en siete bibliotecas ajenas a Enveda. Acotó la búsqueda a diferencias de masa compatibles con cambios químicos concretos como añadir un oxígeno, cambiar una metilación o cambiar el estado de oxidación de un alcohol.
2. Comparó productos y pérdidas neutras. Exigió al menos tres coincidencias uno a uno para puntuar un espectro. Agregó las distintas adquisiciones y conservó hasta cinco moléculas de referencia por polaridad.
3. Aplicó ediciones locales de estructura a esos análogos. Descartó grafos que no sobrevivían la sanitización de RDKit o no concordaban con el precursor dentro de 10 ppm. El orden depende de la similitud de estructura con las referencias, ponderada por el parecido de sus espectros.
4. Para R77b se omitió la búsqueda directa en catálogos. Todas las estructuras propuestas procedieron de estas ediciones. Se excluyeron del banco de espectros las identidades de las consultas y sus alias conocidos. No se usaron espectros de la propia molécula, nombres, datos o pesos NIST, internet ni el valor del identificador para reconocerlas. El protocolo y las elecciones se fijaron antes de unir respuestas y predicciones.

## Prueba nueva del componente

Se preveían hasta 80 productos naturales. Tras excluir masas vistas en R67B y R69, otras identidades revisadas, esqueletos repetidos y consultas sin tres energías individuales, quedaron 32 de la fuente pública Enveda NP-examples. Cada una tenía un esqueleto distinto. La selección no consultó si el método podía generar la respuesta.

| En las mismas 32 consultas | Top 1 | Top 3 | Top 25 | MRR@25 |
|---|---:|---:|---:|---:|
| Referencias seleccionadas por los fragmentos | 9 | 10 | 11 | 0,2951 |
| Controles seleccionados por masa, media de 49 | — | 3,43 | 5,06 | 0,0980 |
| Mejor control por métrica | — | 7 | 8 | 0,1771 |

Cada control conservó los desplazamientos de masa del precursor, la polaridad, el número de referencias y los pesos asignados a sus posiciones. Cambió qué identidades ocupaban esas posiciones. Se permitieron coincidencias con los donantes observados y se preservó la unicidad dentro de cada control. Hubo 24 consultas con análogos, 20 con al menos una estructura propuesta y 11 con la respuesta en las propuestas. De los 10 aciertos top 3, ocho se obtuvieron en consultas con cuatro o más candidatas. El incremento top 25 por consulta frente a la media de los controles fue de 18,6 puntos porcentuales (intervalo bootstrap por consulta del 95 % de 7,3 a 31,0). Este intervalo describe este panel, con 32 esqueletos distintos.

## Integración con V589

Se usaron las 40 listas de la reproducción R74 de V589. Las 24 identidades retiradas siguieron excluidas de la recuperación directa en el catálogo. El módulo podía generarlas desde un análogo permitido.

| Método | Top 1 | Top 3 | Top 25 | MRR@25 local |
|---|---:|---:|---:|---:|
| V589 en R74 | 17 | 22 | 24 | 0,5000 |
| V589 con el generador integrado | 17 | 22 | 26 | 0,5098 |

Se modificaron siete listas. Oximatrina y matairesinol pasaron de ausentes al cuarto lugar. Ninguna respuesta salió del top 25. Pectolinarina pasó del cuarto al séptimo lugar. El intervalo pareado del 95 % para el cambio de MRR fue de −0,0054 a +0,0295. Se conservaban los tres líderes por construcción. El 0,487 de referencia es el marcador público comunicado para V589. Estas cifras del panel no constituyen una predicción del marcador de Kaggle.

| Estructura ausente en V589 y generada desde una referencia | Resultado al integrar |
|---|---|
| Oximatrina | Puesto 4. Un análogo con diferencia de un oxígeno permitió proponer el N-óxido que había fallado en la revisión química. |
| Matairesinol | Puesto 4. Dos referencias respaldaron rutas con diferencias de metilación u oxigenación. |
| 4-metilumbeliferona | Primera en el orden auxiliar. La puntuación de similitud estructural ponderada quedó por debajo de la condición de inserción. |
| N-p-cumaroiltiramina | Primera en el orden auxiliar. También quedó por debajo de la condición de inserción. |
| Yohimbina | Primera en el orden auxiliar. La similitud de biblioteca del líder existente fue 0,9008 y activó la protección de la lista completa. |

En las cinco, la primera posición auxiliar se refiere a las estructuras disponibles para este módulo. Las tres retenidas por la integración se identificaron al evaluar los casos. Promoverlas retrospectivamente habría contaminado la validación. El ensayo en 32 moléculas midió el generador por separado y no incluyó una ejecución completa de V589.

## Otro dominio

En 80 identidades de Enveda-180 con ambas polaridades, ninguna de las 80 estructuras estaba en todo el catálogo COCONUT R35. La auditoría encontró las 80 dentro de su ventana de masa en la unión pública de estructuras de entrenamiento y COCONUT. El módulo de generación, aplicado sin consultar esa unión y con las referencias positivas, emitió propuestas en 14 consultas y logró 0 aciertos. Es un límite de cobertura y de transferencia que debe figurar junto al resultado de productos naturales.

## Siguiente confirmación

Congelar V589 y el generador actual. Probar V589 solo y V589 con propuestas en un panel nuevo de productos naturales, con moléculas y esqueletos disjuntos de R67B, R69 y R77b. Mantener la retirada de identidades y alias en todas las bibliotecas y en la recuperación directa. Medir aciertos top 25 y top 3 nuevos y desplazados, MRR pareada y número de consultas sin análogos. Mantener un estrato fuera de productos naturales para medir daño. La posibilidad de que dos referencias lleguen a la misma estructura por rutas distintas queda como hipótesis de integración para otro panel de desarrollo. R77/R77b no autorizan inferir que se alcance 0,5 público.

## Reproducción

Ejecutar `.venv\Scripts\python.exe -B -X utf8 experiments\r77_spectral_analogs\run.py` desde la raíz del espacio de trabajo de investigación CASMI. El script lee el catálogo R35, el índice de análogos de 2.539.608 espectros y los datos y salidas locales de R20, R67B, R69, R71–R74 y R76. Los binarios, índices y datos de la competencia permanecen en el espacio de trabajo original. Se verifican hashes de los dos índices. Un clon de esta rama por sí solo carece de esos insumos. Se ejecutó en CPU, a un hilo, sin GPU y sin red. Las decisiones por molécula de los aciertos, controles agregados, certificados criptográficos y limitaciones están en `results.json`. No se hizo un envío a la competición.

COCONUT se usó bajo CC BY 4.0, del proyecto COCONUT y sus contribuyentes, versión de septiembre de 2026. La descripción de las transformaciones del catálogo está en `data/external/coconut/COCONUT_ATTRIBUTION.md` del espacio de trabajo. [COCONUT](https://coconut.naturalproducts.net/) · [Licencia](https://creativecommons.org/licenses/by/4.0/)
