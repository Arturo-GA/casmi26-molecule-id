# Exp73. Scorer V8 con control donante

V8 distinguió los espectros reales de los donantes al ordenar su inventario, pero perdió MRR al aplicar su cabeza protegida sobre Exp64. El rescate corroborado por ICEBERG recuperó **Linderene acetate** en el puesto 25 de CIeaD. ICEBERG por sí solo ya recuperaba esa conectividad. Los dos brazos de cola tuvieron el mismo ΔMRR global de +0,000136. [Protocolo fijado](PROTOCOL.md) · [Resultados y rangos](results.json)

| Brazo frente a Exp64 | Rypar ΔMRR | CIeaD ΔMRR | Myco ΔMRR | Global ΔMRR | Primeros ganados / perdidos | Top 25 rescatados / perdidos |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cabeza V8 real | 0 | −0,030833 | +0,013072 | −0,018707 | 3 / 14 | 0 / 0 |
| Cabeza donante | −0,011628 | −0,005000 | −0,009804 | −0,006803 | 0 / 4 | 0 / 0 |
| Cola V8 real + ICE | 0 | +0,000200 | 0 | +0,000136 | 0 / 0 | 1 / 0 |
| Cola V8 donante + ICE | 0 | 0 | 0 | 0 | 0 / 0 | 0 / 0 |
| Cola ICE sola | 0 | +0,000400 | −0,000784 | +0,000136 | 0 / 0 | 2 / 1 |

El IC 95 % pareado de la cabeza real fue [−0,032880, −0,003968]. La cola real cambió 22 listas y la del donante cambió 12. ICE solo cambió 200 listas, añadió también Curzerenone y desplazó Erinacine B del último puesto. En el ranking directo del inventario evaluado, V8 obtuvo 21 primeros puestos y MRR@25 de 0,159208, frente a 8 y 0,083277 con donante. El resultado de ranking directo es un diagnóstico del modelo. [Pares por consulta](paired.csv) · [Listas congeladas](blind.json)

Se puntuaron 60.558 pares consulta–candidata (30.279 por brazo), con 289 consultas pareadas y 269 ventanas completas de ICEBERG. Cinco consultas Rypar no tenían suficientes picos válidos para V8. Las dos ramas conservaron el mismo precursor numérico, aducto, modo y energía de entrada. Los fragmentos donantes salieron de otra adquisición con el mismo aducto. En 50 de 422 adquisiciones pareadas coincidía también el precursor medido del espectro de origen. La diferencia relativa mediana del precursor de origen fue 0,42 % en Rypar, 0,37 % en CIeaD y 0,83 % en Myco. El mayor desajuste fue 24,88 %. [Asignaciones ciegas de donantes](donors.json) · [Sello de inventario](input_freeze.json)

Se usó el checkpoint publicado `46167ada…b5c` y el scorer genérico archivado en .531. La fórmula recalculada produjo 6,201298 frente a 6,201298 en el parquet del scorer, con error absoluto de 5,6 × 10⁻⁷. El SHA-256 de `train.parquet` local coincide con el audit publicado de V8, que registra 277.174 identidades y cero entradas externas. La comparación cubre modelos y reglas retrospectivos en los paneles existentes. [Sello de puntuación](score_freeze.json) · [Auditoría de V8](../research_wide/leaders_1208/above_0531/v8/data_audit.json)
