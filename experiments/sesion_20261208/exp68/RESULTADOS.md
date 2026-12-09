# Qué aporta GLACIER sobre ICEBERG en las mismas ventanas

El consenso de ambos atlas recuperó **5 de 13 omisiones** de top 25 en 52 moléculas y desplazó un acierto anterior. ICEBERG solo recuperó **6 de 13** con la misma pérdida. Las cinco del consenso ya aparecían con ICEBERG. El MRR agregado pasó de 0,33845 a 0,34170 con el consenso y a 0,34260 con ICEBERG solo. Las 52 consultas ya se habían usado en Exp62. [Protocolo](PROTOCOL.md) · [Resultados por molécula](results.json)

| Panel y comparador | Consultas | Omisiones | ICEBERG, rescates / pérdidas | GLACIER, rescates / pérdidas | Consenso, rescates / pérdidas | Consenso con donante |
|---|---:|---:|---:|---:|---:|---:|
| Rypar, CIeaD y Myco sobre Exp64 | 24 | 5 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| MFSA sobre Full1, ventana de PubChem y pool principal | 28 | 8 | 6 / 1 | 5 / 1 | 5 / 1 | 1 / 1 |

El control con donante recuperó daphneodorin E y también perdió edgeworthianin G, que ocupaba el puesto 25. Wikstroelide H entró exclusivamente con ICEBERG. GLACIER contenía la identidad correcta en 44 de las 52 consultas; en los tres paneles con replay de la base figuraba en 20 de 24. Cada bloque de los 51 archivos descargados de GLACIER pasó la comprobación de modelo, fórmula y aducto. La nueva puntuación de ICEBERG reprodujo todos los rangos de Exp62. [Decisiones selladas](freeze.json) · [Recibos de descarga](download.json)

La política secundaria de primer puesto cambió tres listas de MFSA. Daphnepedunin F pasó de tercera a primera exclusivamente con ambos espectros reales; daphneodorin G pasó de segunda a primera también con el donante. La tercera promoción dejó la respuesta correcta en su posición anterior. El cambio agregado de MRR fue +0,02244 para el consenso y +0,00962 para el donante. En las 24 consultas con replay de Exp64 se activó **cero veces**. En MFSA aún falta el comparador nativo con sus protecciones espectrales, por lo que estos cambios no justifican por sí solos un envío. [Política secundaria](HEAD_PROTOCOL.md) · [Evaluación](head_results.json)

### Coste de un banco preparado antes de conocer las consultas

COCONUT y la tabla pública de productos naturales dieron 81.914 fórmulas con ventana en el índice de PubChem, con 446.761 pares fórmula–conectividad. Con un presupuesto de cinco millones de filas de masa (±10 ppm) de PubChem, seleccionar por densidad de productos naturales cubrió 15/52 consultas y conservó **un rescate**, sin pérdidas. Seleccionar solo por frecuencia cubrió 6/52 y conservó cero. Con un millón de filas la densidad cubrió 1/52 y conservó cero. El presupuesto aproxima coste de candidatas; para convertirlo a bytes y tiempo se necesita la distribución de espectros por fórmula. [Cálculo de cobertura](cache_sensitivity.json) · [Índice y criterio](cache_policy.py)
