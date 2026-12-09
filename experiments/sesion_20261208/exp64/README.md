# Exp64. FRNet protegido con respaldo ICEBERG + ISDB

Sobre los 294 replays nativos .531, la combinación que prioriza FRNet y usa el ascenso de Exp19 cuando FRNet se abstiene logró **+0,029420 MRR@25**. Cambió 96 listas, ganó 19 primeros puestos y perdió 6. Rescató cuatro identidades en top 25, sin perder ninguna. Mejoró a ambos comparadores en CIeaD y Myco e igualó Exp19 en Rypar. [Protocolo](PROTOCOL.md) · [Sello ciego](freeze.json) · [Resultados pareados](results.json)

| Regla | Rypar ΔMRR | CIeaD ΔMRR | Myco ΔMRR | Global ΔMRR | Primeros ganados / perdidos | Rescates / pérdidas top 25 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FRNet protegido sobre .531 | 0 | +0,019167 | +0,022876 | +0,017007 | 11 / 3 | 0 / 0 |
| Exp19 cabeza y cola | +0,032946 | +0,011019 | +0,010370 | +0,014114 | 9 / 3 | 4 / 0 |
| 1. FRNet protegido y cola Exp19 | +0,000969 | +0,019575 | +0,023660 | +0,017562 | 11 / 3 | 4 / 0 |
| 2. FRNet, respaldo Exp19 y cola | +0,032946 | +0,027686 | +0,033246 | **+0,029420** | **19 / 6** | **4 / 0** |
| 3. Exp19 completo y después FRNet | +0,032946 | +0,025186 | +0,023442 | +0,026019 | 17 / 6 | 4 / 0 |
| 2. FRNet con espectro donante | +0,032946 | +0,023519 | +0,000566 | +0,020916 | 15 / 6 | 4 / 0 |

El brazo 2 obtuvo +0,015306 frente a Exp19 (IC pareado 95 % [+0,002268, +0,028912]) y +0,012413 frente a FRNet solo (IC [−0,001057, +0,026758]). Real menos donante aportó +0,008503 (IC [−0,001134, +0,019841]). Rypar mantuvo el mismo patrón en la sensibilidad de 42 identidades (+0,033730 frente a .531). Estos tres paneles ya motivaron estudiar los dos canales. [Listas ciegas](blind.json) · [Rangos evaluados](paired.csv)

Al remuestrear 173 familias, el IC 95 % fue [+0,013285, +0,048737] frente a .531, [+0,004137, +0,029063] frente a Exp19 y [+0,000392, +0,027429] frente a FRNet. La mejora global sobre ambos comparadores se conservó al retirar cada fuente por separado. [Sensibilidad por familia y fuente](scaffold_check.json)

Se observaron dos acuerdos de cabeza sin conflictos con FRNet real. El donante produjo dos desacuerdos, uno en CIeaD y otro en Myco. En ambos, la preferencia por FRNet reemplazó la cabeza exacta de ICEBERG + ISDB. La regla de precedencia conserva ese resultado bajo el control, sin incorporar excepciones por identidad. [Detalle de acuerdos y desacuerdos](results.json)

El tercer brazo reproduce el FRNet protegido de Exp53 sobre las listas completas de Exp19. Sus rangos coinciden en 294/294 consultas con los rangos publicados, tanto real como donante. La misma paridad se obtuvo en los tres comparadores. Exp58 había combinado FRNet con Exp49 sobre Exp19. Los brazos 1 y 2 parten de FRNet sobre .531 nativo y aplican la cola de Exp19 después de fijar la cabeza. [Exp53](../exp53/PROTOCOL.md) · [Exp58](../exp58/README.md) · [Paridad de referencias](reference_parity.json)

## Paquete local del segundo brazo

FRNet se puntuó de nuevo con el fragmentador, los pesos y las funciones de protección originales. El banco compacto volvió a producir las ventanas de Exp19. Coincidieron exactamente las 294 listas reales y las 294 del donante, incluidos los dos conflictos de su control. La prueba local del adaptador de notebook completó 81 operaciones de puntuación sobre tres consultas y conservó el CSV de entrada. [Paridad de ejecución](competition_candidate/verification.json) · [Prueba del adaptador](competition_candidate/visible_smoke.json)

El paquete local contiene el notebook privado `jarturo/casmi26-exp64-native-frnet-ice-tail` y sus metadatos. Conserva las 41 celdas originales de .531 y añade una celda offline que genera la cabeza FRNet, completa los votos del banco compacto y verifica los recibos antes de publicar el CSV de la sesión. La paridad por CLI del banco completo queda vinculada al sello del notebook. [Notebook](competition_candidate/kernel/casmi26-exp64-native-frnet-ice-tail.ipynb) · [Sello del paquete](competition_candidate/package_freeze.json) · [Paridad CLI](../exp19/competition_candidate/compact/full_cli_parity.json)
