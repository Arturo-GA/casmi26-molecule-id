# Corrección de preparación y sensibilidad de grafos

Se corrige el cargador siguiendo la preparación publicada. Se conservan todas las filas MIST ordenadas por m/z. La primera aparición de la fórmula precursora recibe intensidad 1,1 y se añade un token de precursor solo si falta. La preparación del candidato descarta cualquier SMILES multicomponente antes de canonicalizar. Las entradas y salidas del primer ensayo quedan archivadas en sus rutas originales.

La corrida corregida conserva las ventanas, fórmulas, clave de equivalencia oficial, regla de ranking y agregación por vistas. Se fijan dos sensibilidades de grafo antes de volver a consultar las etiquetas:

- **Estereoquímica.** Para la misma conectividad y tautómero del brazo principal, se usa un SMILES canónico isomérico si alguna fuente de candidatos la especifica. Se prioriza el mayor número de centros y enlaces con estereoquímica explícita, y después el SMILES en orden lexicográfico. Los centros ausentes se dejan sin asignar.
- **Tautomería.** Se puntúa el grafo del brazo estéreo, el tautómero canónico de RDKit cuando conserva la fórmula y clave oficiales, y hasta dos grafos adicionales con conectividad tautomérica distinta observados en las fuentes. Los dos adicionales se ordenan por SMILES canónico sin estereoquímica, y para cada uno se aplica la misma regla estéreo. Se conserva un grafo por conectividad tautomérica. Se promedian los scores de los grafos con igual peso, tanto para el espectro como para el control.

Las sensibilidades se comparan por separado. No se generan configuraciones estereoquímicas ni se elige un modo por el rendimiento observado. Se ejecutan las tres variantes con el mismo checkpoint, CPU y las mismas consultas ciegas. Cada corrida guarda hashes y el número de grafos por identidad. Las etiquetas se consultan al evaluar los hashes congelados.
