# Identificación por masa exacta y absorción ultravioleta

Nielsen y colaboradores publicaron en 2011 una biblioteca LC-DAD-TOFMS de 719 estándares microbianos. La columna de absorción aporta bandas ópticas medidas y una observación ortogonal a la fragmentación MS/MS. El-Elimat y colaboradores publicaron en 2013 un conjunto fúngico independiente de 172 metabolitos con máximos UV y otras mediciones. [Nielsen 2011](https://doi.org/10.1021/np200254t) · [El-Elimat 2013](https://doi.org/10.1021/np4004307)

## Cota y compuerta

Se censan los Parquet ciegos Rypar, CIeaD y Myco, además de train y test públicos de CASMI. La regla solo se puede aplicar si la consulta trae máximos UV medidos o una traza óptica vinculada experimentalmente al pico precursor. No se imputan máximos UV desde una estructura candidata ni desde sus picos MS/MS. Se conservan todas las alternativas si una de ellas carece de dato UV comparable, si los solventes o pH son incompatibles o si la consulta solo reporta absorción terminal u hombros indefinidos.

La prueba de techo usa las filas reales de Nielsen con fórmulas y masas neutras publicadas. Ante más de un candidato dentro de ±10 ppm, se retienen todos los que permiten asignar cada máximo UV de la consulta a un máximo distinto de la referencia con tolerancia de ±10 nm. Si se publica intensidad relativa, se usan bandas de al menos el 10 %. Los hombros y el campo `End` quedan fuera. Si ningún candidato cubre los máximos, hay abstención. Como control se permutan, con semilla fija, los conjuntos de máximos entre registros que tienen el mismo número de bandas.

En esta cota técnica el lado consulta lee los máximos de la misma ficha histórica que está disponible al menos para la identidad correcta. La cifra de separaciones es optimista y no mide exactitud prospectiva. Una confirmación computaría la misma regla con datos ópticos medidos de forma independiente y congelaría las listas antes de cruzarlas con las identidades. [Suplemento público](https://doi.org/10.1021/np200254t.s001)
