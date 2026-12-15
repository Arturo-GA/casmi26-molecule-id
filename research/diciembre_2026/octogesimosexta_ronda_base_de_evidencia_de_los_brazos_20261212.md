# Ronda 86 — Cuánta evidencia sostiene de verdad la elección de brazo

Fecha: 12-dic-2026. Conteos propios sobre `exp93/tabla_357.csv`.

## Control cruzado de mis propios números

Mi medición de la ronda 81 reproduce el `baseline_rank` de esa tabla dentro de una o dos consultas
por panel: ciead 0,4562 contra 0,4549; myco 0,3073 contra 0,3473; rypar 0,2539 contra 0,2825. La
diferencia de myco son dos consultas, y lo más probable es mi receta de clave (RDKit 2026.09.3
frente a 2026.03.3). Queda anotado como margen de error de mis cifras.

## Cuánto mueve cada brazo frente a la base, sobre 357 consultas

| Brazo | Consultas movidas | clase 2 | clase 3 | Gana 1.º | Pierde 1.º |
|---|---|---|---|---|---|
| FRNet + cola (brazo 1) | **20** | 19 | 1 | 11 | 4 |
| Exp64 (FRNet + ICEBERG + cola) | **38** | 37 | 1 | 22 | 7 |

## MRR@25 por clase

| Población | n | base | Exp64 | brazo 1 |
|---|---|---|---|---|
| clase 2 | 299 | 0,4844 | 0,5180 | 0,5000 |
| clase 3 | 58 | 0,1198 | 0,1284 | 0,1284 |

Casi toda la diferencia entre brazos vive en clase 2.

## Por panel

| Panel | n | base | Exp64 | brazo 1 |
|---|---|---|---|---|
| ciead | 200 | 0,4549 | 0,4826 | 0,4744 |
| myco | 51 | 0,3473 | 0,3805 | 0,3709 |
| rypar | 43 | 0,2825 | 0,3154 | 0,2834 |
| mycoext | 23 | 0,2696 | 0,3526 | 0,2696 |
| **mfsa** | 40 | **0,6185** | **0,6185** | **0,6185** |

**mfsa no mueve ni una consulta en ningún brazo.** 40 de las 357 no aportan nada a la elección.

## Inferencia

Juntando con la ronda 85 (cero consultas de clase 1): la elección entre brazos se decide con 20 a
38 consultas movidas, prácticamente todas de clase 2, ninguna de clase 1 porque no existen en el
panel, y una sola de clase 3. El perfil privado asigna a clase 2 entre el 20 % y el 45 %. No digo
que la elección esté mal; digo que su base de evidencia es mucho más estrecha de lo que parece al
leer un MRR calculado sobre 357.

Esto encaja con la ronda 68: con ~130 moléculas, el leaderboard público tampoco puede resolver
diferencias que mueven ese número de cabezas. Ninguno de los dos instrumentos puede decidir esto.
