R71: revisión química individual de40 casos, antes de revelar sus respuestas

Leer A01.json ... A40.json. Cada paquete contiene todas las observaciones de una
consulta, resumidas a los40 picos más intensos por espectro. Axx_spectra_full.json
conserva todos los picos originales, sin renormalizar, junto con aducto, energía,
instrumento, polaridad, precursor e intensidad de pico base. Los identificadores
de espectro son nuevos y sólo tienen significado dentro del paquete.

Se incluyen los40 casos R69, mezclados por hash fijo. No se seleccionaron por
fallo, rareza, dificultad, familia ni éxito de una transformación. El revisor no
recibe la respuesta, su posición, el grupo de referencia retirada/control ni la
correspondencia con identificadores de R69. No abrir curator_private.

Cada Cxxx identifica una opción estructural dentro de un caso. Los SMILES son
predicciones observadas: Top25 original y corregido, propuestas generadas, o
moléculas de partida usadas para generar análogos. Estas últimas se marcan
analogue_parent_seed: pueden tener otra masa y no son candidatas finales por
el mero hecho de estar incluidas. Una molécula puede desempeñar varios roles.

La fórmula, los átomos, la masa exacta y otros descriptores se calculan desde el
SMILES de cada opción. NO son la fórmula verdadera ni propiedades conocidas de
la respuesta. La masa neutral estimada del caso se deriva sólo del precursor
observado bajo [M+H]+. Los errores de masa comparan esa estimación con la opción.

baseline_top25_candidate_ids y final_model_ranks representan órdenes del MODELO.
El campo baseline_rank dentro de model_evidence es su rango intermedio0.465.
NINGUNO significa posición real de la respuesta. Los rangos de canal cero
indican ausencia. neural_score, ICE/GL, similitud y library_max no son
probabilidades calibradas. Los datos faltantes se expresan como null o lista
vacía; no rellenarlos con evidencia inventada. Las opciones se deduplican por
identidad métrica del mismo modo que en la auditoría; los SMILES se preservan.

Objetivo de revisión para CADA Axx, antes del cruce:
1. Proponer hasta3 estructuras ordenadas, con sus Cxxx o SMILES nuevos si existe
   justificación externa. Puede abstenerse o declarar empate irresoluble.
2. Justificar con picos, pérdidas neutras, patrón de energía y química plausible;
   separar evidencia observada de inferencia y del apoyo de los modelos.
3. Registrar alternativas descartadas y qué observación concreta las contradice.
4. Registrar información ausente y fuentes externas realmente consultadas.
5. Expresar confianza como valoración cualitativa; no inventar probabilidades.

Una propuesta de estructura externa es válida como hipótesis, pero no se
garantiza que la respuesta esté entre las opciones. Nunca se inyectó la verdad.
No inferir éxito por haber producido una explicación química plausible.

Formato sugerido del registro congelable por caso:
  case_id; top3[{candidate_id o smiles, justificacion, evidencia}];
  abstencion; incertidumbre; alternativas; informacion_faltante;
  fuentes_externas[{url,afirmacion_utilizada}]; fecha.
Congelar todos los registros y sus hashes ANTES de pedir el cruce al custodio.
No corregir elecciones retrospectivamente ni sustituir una abstención tras
ver la respuesta. El análisis posterior etiquetado deberá distinguir hipótesis
previa de explicación posterior.

Alcance: postmortem de un panel ya evaluado cuyos agregados se conocen. Los
resultados individuales siguen ocultos, pero la similitud de biblioteca y los
modelos pueden sugerir familiaridad. Las moléculas NP públicas fueron vistas
por pesos y por desarrollo comunitario. Esta revisión apoyada por modelos no
es una prueba nueva de generalización, un modelo entrenado ni un puntaje Kaggle.
