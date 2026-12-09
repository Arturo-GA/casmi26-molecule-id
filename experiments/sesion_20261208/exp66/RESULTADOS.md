# Cobertura de bibliotecas publicadas frente a 334 productos naturales

MassBank de noviembre y las dos versiones examinadas de Spectraverse aportaron **cero conectividades confirmadas entre 81 omisiones actuales**. El denominador abarca 68 omisiones de Exp64 en los tres replays completos de .531 y 13 del comparador Full1 + PubChem ampliado de MFSA. Las tres bibliotecas sí devolvieron muchas de las 250 identidades públicas de Enveda usadas como control positivo.

| Biblioteca | Registros MS² leídos | Registros con fórmula compatible o misma clave directa que algún estándar externo | Identidades verificadas en los 334 | Control Enveda |
|---|---:|---:|---:|---:|
| MassBank 2026.11 | 122.728 | 4.578 | 0 | 212/250 |
| Spectraverse 1.0.1 | 488.797 | 23.578 | 0 | 244/250 |
| Spectraverse 1.0.3 | 464.228 | 22.558 | 0 | 244/250 |

Se leyó el ZIP completo de MassBank y ambos índices completos de Spectraverse. El cruce usa la conectividad canónica de CASMI después del filtro de fórmula o conectividad directa. Una entrada de MassBank con fórmula compatible carecía de estructura resoluble. Las dos versiones de Spectraverse comparten gran parte de sus registros. Los paneles se seleccionaron originalmente por ausencia en referencias previas. El contraste con los ejemplos de Enveda mide precisamente cuánto puede cambiar el aparente valor de un catálogo según la selección del panel. [MassBank](massbank_scope.json) · [Spectraverse 1.0.1](spectraverse101_scope.json) · [Spectraverse 1.0.3](spectraverse103_scope.json) · [Publicación y archivo completo de MassBank](https://doi.org/10.5281/zenodo.24082491)

## Posibles consultas independientes

La biblioteca PASL de Wageningen aportó 165 espectros, con 137 de calidad 1. Al evaluar por la conectividad de la competición, esos 137 espectros correspondían a **61 identidades y las 61 estaban en el entrenamiento**. El dataset incluye vistas de sodio, potasio y dímeros. Sirve para estudiar condiciones instrumentales con moléculas conocidas. [Cruce por identidad](pasl/audit.json) · [Depósito original de Wageningen](https://doi.org/10.25345/C59Z90Q94)

En doce publicaciones individualizadas de Spectraverse, 1.764 identidades pasaron la comprobación de masa, aducto, estructura y número de picos. Solo cuatro quedaron fuera del entrenamiento y de los tres índices de referencia examinados. Las cuatro proceden del mismo estudio de metabolitos de nematodos. Para considerarlas estándares de la métrica habría que confirmar para cada una la asignación exacta de posición. El estudio combina asignaciones por NMR, síntesis y espectrometría. En MassBank, 175 estructuras con correspondencia en la tabla de productos naturales, registro fechado en 2026 y precursor/aducto compatibles ya figuraban en el entrenamiento. [Censo de los doce estudios](independent_sources.json) · [Censo de MassBank](independent_massbank.json) · [Artículo de Artyukhin](https://doi.org/10.1021/jacs.7b11811)
