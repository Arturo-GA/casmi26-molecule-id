# Exp59. Ranking discriminativo de isómeros

El ajuste usa **400 fórmulas, 1.600 conectividades y 3.189 espectros protonados** de Enveda-180. Cada fórmula tiene cuatro identidades y cada prueba de validación cruzada retiene las fórmulas completas. Se excluyeron las 210 identidades retenidas de Exp57 y sus 131 esqueletos genéricos. Durante el recorrido hash se descartaron 148 candidatos por su esqueleto. El intervalo de masas neutras del grupo de ajuste fue 241,1103–427,1930 Da. Se reutilizaron 20 perfiles del ICEBERG congelado y se generaron 1.580 en cuatro lotes. El conjunto quedó completo. [Protocolo](PROTOCOL.md) · [Selección sellada](cohort.json) · [Simulación](profiles/plan.json)

| Validación cruzada por fórmula | Primeros / 1.600 | MRR@25 | ΔMRR frente a ICEBERG |
| --- | ---: | ---: | ---: |
| ICEBERG nativo | 1.338 | 0,911927 | 0 |
| Verificador agrupado | 1.417 | 0,938177 | +0,026250 |
| Identidad correcta rotada dentro de la fórmula | 15 | 0,271875 | −0,640052 |

El verificador ganó 108 primeros puestos y perdió 29. La mejora fue positiva en los cinco pliegues. El IC 95 % por fórmula fue [+0,018801, +0,033958]. El control desplaza siempre la identidad correcta a otra candidata de la misma fórmula. Su resultado sirve como control de orientación de la supervisión. [Puntuaciones cruzadas y por pliegue](cv_results.json) · [Coeficientes finales sellados](model.json)

## Desafío retenido de isómeros

Exp59 no superó la condición preespecificada de transferencia. Se evaluaron las 190 identidades con rivales, con 287 espectros protonados y 116 familias. Veinte de las 210 identidades originales carecían de rivales. Cada consulta tenía entre 2 y 65 candidatas, con mediana de 34, frente a cuatro en el ajuste. La verdad se añadió explícitamente a todas las listas de este desafío. [Definición de Exp57](../exp57/ISOMEROS.md) · [Decisiones y rangos](heldout_results.json)

| Desafío retenido | Primeros / 190 | Top 5 | Top 25 | MRR@25 | ΔMRR |
| --- | ---: | ---: | ---: | ---: | ---: |
| ICEBERG nativo | 114 | 160 | 185 | 0,700830 | 0 |
| Verificador | 110 | 166 | 184 | 0,693424 | −0,007406 |
| Identidad correcta rotada | 1 | 24 | 87 | 0,075454 | −0,625376 |

El verificador ganó cinco primeros puestos y perdió nueve. El IC 95 % por familia de ΔMRR fue [−0,034931, +0,018685]. El ajuste compartió una fórmula con el desafío y ninguna de sus identidades objetivo, familias genéricas objetivo ni conectividades rivales. El inventario externo de SpecBridge indica 175 identidades en su partición de entrenamiento de MassSpecGym. En las otras 15, el ΔMRR descriptivo fue −0,050, con cero primeros ganados y dos perdidos. [Paridad y exposición](heldout_parity.json)

Se reconstruyeron los 6.434 perfiles rivales a partir de 124 lotes con recibos verificados. Los 6.434 coinciden exactamente con el banco global de Exp19 en masas e intensidades. Las 190 posiciones nativas, los tamaños de sus listas y el número de espectros por consulta coinciden con Exp57. [Recibo del banco](challenge_bank/bank.json) · [Paridad con el banco global](challenge_bank/parity.json) · [Posiciones nativas Exp57](../exp57/isomer_pairs.csv)

## Transferencia a Exp19

El preflight reprodujo la secuencia de conectividades de las 294 listas publicadas por Exp19 cabeza + cola en Rypar (43/43), CIeaD (200/200) y Myco (51/51). Se comprobó la paridad con las listas selladas y sin usar las etiquetas externas. [Recibo de paridad](../exp19/catalogue_cache/bank_validation/submission_parity.json) · [Sello de entrada](external/plan.json)

En las ventanas completas de Rypar, CIeaD y Myco, la regla podría cambiar el líder forward en 37/38, 179/183 y 47/48 casos, respectivamente. El líder único de ISDB ya está entre los isómeros del líder forward en 21, 130 y 29 desacuerdos. En otros 15, 23 y 12 casos, un cambio de isómero podría romper un acuerdo existente. Estos recuentos ciegos miden la posibilidad de intervenir. [Regla de transferencia](TRANSFER.md)

El precedente `isolayer_0520` del 5 de diciembre obtuvo 0,462 a partir de una base pública de 0,520. Su LightGBM IR2L reorganizaba las posiciones finales de isómeros de igual fórmula, con 80 características y un prior de rango. El protocolo de Exp59 habría aplicado el verificador a ICEBERG antes del acuerdo con ISDB y medido por separado los cambios de líder y de consenso. El resultado retenido cerró esa fase y las etiquetas externas quedaron sin consultar para Exp59. [Recibo 59369484](../research_wide/team_receipts.csv) · [Transferencia preespecificada](TRANSFER.md)
