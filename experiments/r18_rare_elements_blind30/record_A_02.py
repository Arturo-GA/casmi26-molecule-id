from decisions import record

record('E08','C01 C03 C02','baja',
 'Ningún candidato explica bien 173.096, 144.067, 172.086 y 200.080. Orden provisional C01 por masa y escasa cobertura, sin identificación defendible.',
 'Precursor publicado como 328.0: una ventana de 10 ppm puede excluir la molécula real por redondeo. La pérdida aparente cercana a 128 no se debe tratar como identificación de HI cuando el precursor es impreciso. No hay evidencia suficiente para elegir uno de los tres candidatos.',
 'Detectar conjunto de candidatos posiblemente incompleto antes de forzar una identidad.',True)
record('E09','C02','alta',
 'C02 permite la pérdida 97.978 de H3PO4 y el producto 186.016 del extremo fosforilado, junto con 88.040 del aminoácido. La serie de hidrocarburos grandes es compatible con el núcleo esteroidal, ausente en los demás candidatos.',
 'La cobertura por cortes es baja; varios productos implican procesos sucesivos. Las composiciones no prueban una ruta específica.',
 'Conectar pérdida de fosfato, cabeza polar y resto hidrofóbico.')
record('E10','C01 C08','alta',
 '153.023 corresponde al fragmento heterocíclico azufrado de C01, y 213.015 al resto de azúcar-fosfato. Se observan incluso a 10 eV. La señal M+2 del producto principal es pequeña, más compatible con un S que con el Cl de C08; precursor de C01 a 0.1 ppm.',
 'C08 también consigue alta cobertura con dos cortes. La proporción isotópica se usa como pista, sin asumir que el espectro fue adquirido para cuantificar isótopos.',
 'Fragmentos complementarios, ajuste de masa e isótopos como controles de coincidencias espurias.')
record('E11','C02 C01','alta',
 'C02 explica la pérdida de aproximadamente 74.037 del sustituyente dihidroxipropilo en ambos instrumentos, y los productos 304.077/305.085. C01 casi no explica el espectro. El precursor favorece C02.',
 'Las vistas difieren en intensidad y contienen picos sin asignar; no exigir I− en modo positivo.',
 'El elemento raro no necesita aparecer como ion libre: usar la estructura que lo rodea.')
record('E12','C01 C02','baja',
 'Los iones 78.959, 158.926, 176.935 y 238.893 respaldan la cadena de fosfatos presente en ambos candidatos. C01 queda primero solo por la pequeña cobertura adicional de 256.960.',
 'No hay señal inequívoca que diferencie la base y el azúcar. Misma fórmula, mismo precursor, espectro dominado por el grupo común; la pequeña ventaja por dos cortes no es una identificación fiable.',
 'Separar certeza sobre triphosfato de incertidumbre sobre la identidad completa.',True)
record('E13','C02 C05 C06 C01','media',
 'En la vista qToF, 429.08889 encaja con C11H33O6Si6+, 341.01781 con C7H21O6Si5+, y 149.0449/223.0636 difieren en 74.0187, compatible con una unidad dimetilsiloxano. También encajan 207.0322 y 225.0430 en composiciones con Si. Conjunto favorable al siloxano cíclico C02 aunque la cobertura de dos cortes sea baja.',
 'Las masas de las vistas Ion Trap/QQQ difieren demasiado para tratarlas como alta resolución; el pico 359.029 no tiene una explicación simple. La elección requiere múltiples señales y no solo saber que el panel contiene elementos raros.',
 'Asignación conjunta de fórmulas y unidades repetidas de Si; ponderar precisión real por instrumento.')
record('E14','C02 C01','alta',
 'El ion bencilo 91.057 por sí solo empata C01/C02. La pérdida 97.977 a 30 eV es compatible con H3PO4 y favorece C02, cuyo precursor está a 0.15 ppm frente a −6 ppm de C01. Los fragmentos pequeños crecen al aumentar energía.',
 'Las vistas de alta energía repiten información poco específica; no son cuatro pruebas independientes de identidad.',
 'Combinar pérdida neutra específica con señal bencilo compartida y masa del precursor.')
record('E15','C13 C02 C05','alta',
 'La pérdida 97.9768 produce 289.1012, compatible con la salida de H3PO4 de C13. De ahí a 220.0683 hay aproximadamente 69.033 Da, compatible con una unidad de triazol. Los productos 139.0354/151.0354 concuerdan con composiciones difluoradas del anillo de C13.',
 'C02 logra cobertura parecida sin explicar coherentemente esas composiciones y pérdidas. La enumeración de fórmulas admite alternativas y no valida automáticamente cada enlace roto.',
 'Cadena de fragmentación con pérdida de P y evidencia del resto de la molécula.')
record('E16','C01 C02','alta',
 'Los productos complementarios 435.079/98.096 y la pérdida 97.090 son compatibles con el fragmento aminoalifático de C01; 515.142 indica pérdida de NH3. También se explica 216.951. C02 tiene masa más cercana pero casi ninguna compatibilidad espectral.',
 'Solo dos candidatos y pocos competidores de igual fórmula; el éxito no mediría dificultad con isómeros de C01.',
 'Usar el espectro para superar una preferencia errónea por la masa más cercana.')
record('E17','C01 C03 C04 C02','media',
 'La pérdida 117.079 y el producto 328.005 junto con 116.070 y 72.081 favorecen el sustituyente amino-carbamato de C01. C03 puede imitar parte de los picos mediante dos cortes, pero no ofrece la misma separación directa.',
 'Dos estructuras yodadas de misma fórmula; muchos fragmentos intensos requieren rupturas sucesivas y no se puede descartar C03 con certeza.',
 'Localización de grupos: fragmentos complementarios y penalización de explicaciones menos directas.')
record('E18','C02 C01 C03','alta',
 'C02 explica el producto 84.081 del anillo nitrogenado y la pérdida 100.100 hasta 454.920. El producto 472.931 difiere de este en agua y apoya una ruta sucesiva del grupo hidrazida. Ambos instrumentos concuerdan en los productos principales.',
 'La vista NCE conserva un fragmento grande que el enumerador no explica directamente. La ausencia de I libre no descarta el candidato.',
 'Fragmentos sucesivos y acuerdo entre instrumentos en moléculas halogenadas.')
