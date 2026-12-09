# Concordancia de la fragmentación a distintas energías

En los ejemplos de Enveda con dos o más energías simples, emparejar cada espectro con la energía simulada más cercana consiguió tres identificaciones correctas adicionales. Se mantuvieron 44 propuestas. En los aislados de Rypar, comparando el mismo instrumento y el mismo método de disociación, el cambio mantuvo dos identificaciones correctas en 16 propuestas. La regla más estricta, exigir el mismo ganador a las dos energías extremas, tuvo precisión apreciable en Enveda y falló en su única propuesta de Rypar. La evidencia disponible no justifica gastar una submission en esa regla.

| Modo de puntuación, aciertos / propuestas | Enveda timsTOF, 103 consultas elegibles de 250 | Rypar, 38 elegibles de 43 |
|---|---:|---:|
| Tres perfiles simulados agregados | 22 / 44 | 2 / 16 |
| Perfil simulado más cercano en cada adquisición | 25 / 44 | 2 / 16 |
| Únicamente la menor energía disponible | 29 / 49 | 4 / 22 |
| Acuerdo independiente en los dos extremos | 13 / 16 | 0 / 1 |

El conjunto de candidatos es el mismo para los cuatro modos y se obtiene de ISDB con todas las adquisiciones. La fila de energía menor compara la puntuación dentro de ese conjunto. Los ejemplos de Enveda están en el entrenamiento público de CASMI. Rypar es externo y aporta 300 espectros con método de disociación igual al del espectro inicial de cada consulta. El ensayo de sensibilidad con 338 espectros del mismo instrumento mezcló CID y HCD y dio 5 aciertos frente a 4 con perfiles agregados. Ninguna de estas cifras mide una mejora sobre una base 0,531 que también haya recibido todos los espectros. [Enveda](enveda/scores.json) · [Rypar con método de disociación fijo](rypar_same_method/scores.json) · [Sensibilidad por instrumento](rypar/scores.json)
