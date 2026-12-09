# Exp55 · Traslado de ramas de un anillo aromático

**Cero rescates en los cuatro paneles.** El generador reconstruyó nueve verdades, dos de ellas ausentes de `.531`. Esas dos, Kakuol y Skullcapflavone I, ya estaban en el ranking de Exp19 y en el índice PubChem local. Ninguna ganó la selección. Se generaron 3.966 conectividades distintas en total, 3.367 fuera simultáneamente de la lista basal, de la ventana Exp19 de su consulta y del índice local PubChem para al menos una consulta. Ninguna de estas últimas coincidió con una verdad.

Para cada uno de los cinco primeros padres distintos del ranking ICEBERG fresco de Exp19, se generaron los productos que resultan de trasladar una rama exocíclica a otro carbono con H en el mismo anillo aromático de seis miembros. El generador valida fórmula, carga y conectividad, elimina equivalencias con los padres y deduplica por la clave métrica. Se comprobaron en CPU la invariancia frente a la simetría del tolueno y los dos productos orto y meta obtenibles desde el isómero para de metilanisol. [Protocolo](PROTOCOL.md) · [Generador](generate.py)

La regla conserva el orden basal y prueba una sola inserción al final. Exige al menos dos identidades padre distintas o que el producto supere a todos los padres con el `f.z` de Full1. Los conteos de apoyo miden identidades estructurales distintas. Una vuelta por dos padres cercanos puede contar dos rutas sin constituir dos observaciones experimentales. A igualdad de apoyo y puntaje se abstiene. Para los tres paneles se usaron los logits congelados de Exp37. MFSA usa el control local Full1 con su pool y el ranking ICEBERG fresco de la transferencia de Exp19. [Exp37](../exp37/PROTOCOL.md) · [Exp19](../exp19/protocol.json) · [Control MFSA](../exp29/local_control/RESULTADOS.md)

## Techo exacto y ablaciones

| Panel | Consultas con padres / con productos | Productos por consulta, sumados | Fuera del basal | Fuera de Exp19 | Fuera del índice PubChem | Exactos / omitidos por basal |
|---|---:|---:|---:|---:|---:|---:|
| Rypar (43) | 38 / 38 | 1.098 | 1.060 | 1.085 | 1.073 | 1 / 0 |
| CIeaD (200) | 183 / 123 | 2.401 | 2.157 | 2.302 | 1.934 | 8 / 2 |
| Myco (51) | 48 / 36 | 607 | 605 | 601 | 591 | 0 / 0 |
| MFSA (40) | 22 / 8 | 63 | 63 | 63 | 63 | 0 / 0 |

El generador probó 8.159 movimientos, con 1.337 rutas que devuelven la identidad del propio padre. La deduplicación contra otros padres de la misma ventana eliminó 149 identidades por consulta. Hubo seis empates en el límite de cinco padres. Los productos respaldados por dos o más identidades padre fueron 41, 144, 8 y 0, respectivamente. La regla de solo apoyo se abstuvo por empate en 11 Rypar, 21 CIeaD y 2 Myco. La regla combinada resolvió sus empates por puntaje. [Resultados por panel](run/results.json)

| Omisión de `.531` | Rango Exp19 | Ventana generada | Padres que la producen | Rango Full1 | Rango donante |
|---|---:|---:|---:|---:|---:|
| Kakuol | 6 | 19 | 1 | 7 | 3 |
| Skullcapflavone I | 32 | 28 | 1 | 7 | 14 |

El brazo combinado real propuso 32, 64, 24 y 1 inserciones en Rypar, CIeaD, Myco y MFSA. El donante propuso 29, 80, 23 y 2. Todos los brazos dieron cero rescates, cero desplazamientos de verdades y ΔMRR@25 de cero. Ningún acierto omitido fue un empate en primer puesto. [Rangos y decisiones CIeaD](run/ciead_paired.csv)

## Reproducción

```powershell
python -B -u exp55/generate.py
python -B -u exp55/score.py
python -B -u exp55/evaluate.py
```

Los productos ciegos y las decisiones quedan fijados antes de consultar las etiquetas. Los recuentos de ausencia de PubChem corresponden al indexado local y a las claves cruda y métrica en ±10 ppm. El índice contiene 105.875.489 filas, 2.027 de ellas sin clave en su archivo alineado. Este recuento permite comparar cobertura contra ese recurso fechado.

La generación tardó 141 s en CPU y la puntuación 24 s, incluida la obtención de los logits MFSA. SHA-256 del sello de predicción `86ed24b8f98e37cb6f475ba37ea7ba5a999461b4583ceb9eb35edfa85d1aa900`. [Sello de generación](run/generation_freeze.json) · [Sello de puntuación](run/prediction_freeze.json)
