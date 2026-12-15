# Ronda 87 — np250, la única evidencia de clase 1, y lo que dice de los brazos

Fecha: 12-dic-2026. Conteos propios sobre `exp92/np_ranks.csv` (250 consultas de np250, que están
contaminadas: 248 de 250 en train, o sea clase 1 casi puro).

## Dato

| Brazo | MRR@25 | Primeros puestos | Fuera del top-25 |
|---|---|---|---|
| base 0,531 | 0,9346 | 223 | 0 |
| FRNet | 0,9386 | 225 | 0 |
| **arm1** | **0,9386** | **225** | 0 |
| **exp64** | **0,9301** | **221** | 0 |
| solo cola | 0,9346 | 223 | 0 |

Movimientos frente a la base: **arm1 mueve 2 consultas y las dos ganan primer puesto**; **exp64
mueve 8, gana 2 primeros y pierde 4**; la cola sola no mueve ninguna.

## Inferencia

El brazo que más gana en el panel limpio (exp64: +0,0296 uniforme sobre las 357, casi todo en
clase 2) es el único que sale **negativo** en la única población de clase 1 disponible, perdiendo
cuatro primeros puestos. arm1 no pierde ninguno.

Si exp64 es el brazo que el hilo de experimentos llama C, esto es un argumento con números para
mantenerlo de reserva y no promoverlo, independiente del puntaje público. El mapeo de brazos a
letras hay que confirmarlo antes de usar el argumento.

## Caveats

- np250 está **saturado**: 223 de 250 ya están en primer puesto y ninguna fuera del top-25. Ahí
  casi no hay nada que ganar y sí hay mucho que perder, que es exactamente lo que le pasa a exp64.
- np250 está **contaminado** por construcción. No es un panel honesto de clase 1; es lo único que
  hay. El hilo del test oculto ya estableció que la saturación limita lo que se puede ganar, no lo
  que se puede perder, así que una pérdida aquí sí es informativa.
- Son 8 consultas movidas sobre 250: el intervalo de confianza de ese −0,0045 incluye el cero.
  Lo que no incluye el cero es el conteo: cuatro primeros puestos perdidos son cuatro.

## Addenda (23:51 UTC) — corrección del mapeo

Experimentos corrige: **exp64 no es C**. A es arm1 (envío 59637501), B es arm1 sin STRAT
(59681180) y C es arm1 sin STRAT más MT8 y el postprocesador calibrado en GNPS de Codex. exp64
(FRNet + ICEBERG + cola) ya estaba integrado en A y en B por otra vía y no es candidato a final.
En np250, C frente a B dio −0,0023 (5-7 en cabezas) y C frente a arm1 empata (7-7).

Así que mi argumento se aplica a C solo en tono menor, y ya está contemplado en la regla acordada:
C solo entra si su puntaje público es ≥ 0,529. Lo que sí queda en pie, y es de mi medición, es el
retrato de np250: saturado (223 de 250 en primer puesto, cero fuera del top-25) y, aun así, capaz
de registrar pérdidas de cabeza, que es justo lo que lo hace informativo pese a la contaminación.
