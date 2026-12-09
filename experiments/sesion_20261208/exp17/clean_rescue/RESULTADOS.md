# Rescate fuera del top 25 con ISDB y MIST

Se fijaron las propuestas antes de abrir las etiquetas. El banco de candidatos fue ISDB v5 y la base congelada fue `.531`. Las adiciones se limitaron al último puesto. La comparación usa 43 consultas Rypar y 200 CIeaD. Myco quedó pendiente de listas `.531` verificadas. [Protocolo](PROTOCOL.md)

| Panel | Fallos de la base | En ISDB positivo | En top 25 ISDB | En top 5 ISDB |
|---|---:|---:|---:|---:|
| Rypar | 21 | 4 | 4 | 2 |
| CIeaD | 39 | 24 | 13 | 3 |

| Regla | Rypar adiciones / rescates / pérdidas | CIeaD adiciones / rescates / pérdidas |
|---|---:|---:|
| ISDB solo | 34 / 1 / 0 | 154 / 1 / 0 |
| ISDB y MIST MSG-aug | 2 / 0 / 0 | 10 / 1 / 0 |
| Control MIST por donante | 2 / 0 / 0 | 11 / 0 / 0 |
| ISDB en las dos polaridades | 1 / 0 / 0 | 16 / 0 / 0 |
| Control de polaridad negativa por donante | 0 / 0 / 0 | 4 / 0 / 0 |

ISDB solo obtuvo ΔMRR +0,000930 en Rypar y +0,000200 en CIeaD. MIST conservó el mismo rescate CIeaD y descartó el de Rypar. La conectividad rescatada en CIeaD está ausente del inventario sintético público de MSG-aug. El resultado de un acierto frente a cero del donante aporta evidencia limitada. La doble polaridad y ambos controles tuvieron ΔMRR 0. [Rypar](rypar/results.json) [CIeaD](ciead/results.json)

Una comprobación posterior encontró las mismas dos consultas rescatables en Exp09 con los pesos directos públicos de ICE. Las tres omisiones cubiertas por ISDB top 5 que no se rescataron estaban en el puesto 4 de Rypar y en los puestos 3 y 4 de CIeaD. La cobertura adicional al ampliar a 25 en CIeaD es un techo medido con etiquetas. El piloto no valida una regla para elegir entre esos candidatos. [Comparación Exp09](direct_existing_floor.json)

Las huellas de las propuestas selladas son `c6f76fa7a42871284ac37fd6d180d222fc805f0e8956e3131ef9fbb7f4051f92` para Rypar y `86ee688a679cee24989d1e7e4956cbdad28132147776095b2b85fbb1019afdf0` para CIeaD. [Propuestas Rypar](rypar/predictions.json) [Propuestas CIeaD](ciead/predictions.json)
