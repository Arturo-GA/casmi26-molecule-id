from decisions import record

record('E19','C02 C03 C01','alta',
 'Pérdida 59.0737 compatible con isopropilamina; 100.1123 y 58.0652 apoyan el extremo aminoalifático de C02. La fragmentación deja 453.983 y varios productos del heterociclo que los otros candidatos no explican.',
 'Evidencia de la estructura acompañante; no es necesario observar I libre. Solo tres candidatos.',
 'Pérdidas de aminas y productos complementarios en moléculas yodadas.')
record('E20','C01 C02','alta',
 '253.0645 se repite en ambos instrumentos; 148.050→120.055 y 225.046→197.051 son diferencias compatibles con CO. El esqueleto aromático carbonilado de C01 encaja mucho mejor que el candidato alifático fosforado C02.',
 'Varias rutas requieren más de dos cortes. No atribuir la decisión a la mera presencia de un elemento raro: ambos candidatos contienen elementos del panel.',
 'Red de diferencias entre fragmentos para discriminar fórmulas raras alternativas.')
record('E21','C01 C02','alta',
 'Pérdida 45.057 compatible con etilamina y producto 44.049 del aminoetilo; C01 puede retener dos Se en 203.883. C02 no contiene N ni un grupo alifático que explique conjuntamente esas señales.',
 'No se ha ajustado formalmente el complejo patrón isotópico de Se; hay picos inconsistentes entre instrumentos. Un solo caso no permite estimar fiabilidad para Se.',
 'Grupo orgánico acompañante y retención de Se; añadir isotopólogos como futura comprobación.')
record('E22','C02 C07','alta',
 'La vista negativa da I−, compatible con C02/C07. La positiva favorece C02: pérdida de 46.0065 del ácido y productos 168.081/169.088/170.096 del núcleo desyodado. C07 no reproduce esa serie con la misma facilidad.',
 'La vista negativa casi solo identifica el elemento, no distingue los isómeros. Los picos minoritarios con masas extrañas se tratan como poco fiables.',
 'Especialización de polaridades: una identifica el elemento y la otra la conectividad.')
record('E23','C03 C21 C04','alta',
 'PO3− en 78.959 y H2PO4− en 96.968, más los fragmentos 195.005/176.995, separan C03 de C21. El ion 112.051 positivo por sí solo no basta: varios candidatos coinciden con él. La masa y las cuatro vistas favorecen C03.',
 'Parte de las vistas contiene interferencias y el fragmento positivo común no debe contarse como evidencia específica.',
 'Fusión selectiva de polaridades y fragmentos fosforados diagnósticos.')
record('E24','C01 C02 C07','baja',
 'No aparece una explicación conjunta convincente. C01 ofrece un grupo bencilamino compatible con 120.080/119.072/104.049; C02 tiene mayor cobertura agregada, pero su asignación de 131.060 a C5H9NO3 se desvía unos 2.6 mDa y una composición C8H7N2 encaja mucho mejor sin un subgrafo evidente.',
 'La combinación 131.060 y 289.019 sugiere una separación estructural que no está resuelta por estos candidatos. Posible falta del candidato real o datos mezclados. El orden es provisional.',
 'Penalizar asignaciones que solo encajan con una tolerancia amplia y detectar candidatos insuficientes.',True)
record('E25','C18 C24 C05','alta',
 '73.0467 concuerda con C3H9Si+; 266.9992, 355.0695 y 281.0509 admiten composiciones coherentes de siloxano. La diferencia 355.0695−281.0509 es 74.0186 Da, una unidad dimetilsiloxano. C18 explica el conjunto pese a su baja cobertura de dos cortes.',
 'Un 73 aislado podría ser contaminación; aquí se exige también concordancia de productos grandes y del precursor. El motor permisivo asigna 73 a candidatos que no tienen una fórmula cercana a tolerancia estricta.',
 'Fórmulas exactas y unidades repetidas para rescatar siloxanos que el enumerador de cortes infravalora.')
record('E26','C01 C02 C03','alta',
 'C01 explica los productos pesados 230.9415 y 218.9541 que retienen yodo, además de 92.049. C02 comparte el producto pequeño 76.031 pero no la serie pesada. El precursor favorece C01.',
 'Cobertura de un pico ligero aislado puede favorecer C02 por casualidad. Algunas señales isotópicas y secundarias no se asignan.',
 'Dar más valor discriminante a fragmentos grandes que conservan el elemento raro.')
record('E27','C06 C04 C13 C07 C08','baja',
 '97.0105/99.0262 y 44.9794 concuerdan con C5H5S+/C5H7S+/CHS+, por lo que desconfío de C08 sin azufre pese a su cobertura del pico principal. C06 queda provisionalmente por su grupo sulfurado, cobertura y productos 220.060/238.071, sin ruta convincente para todos los picos.',
 'Ninguna estructura del conjunto explica bien la serie sulfurada ni simultáneamente las pérdidas 60.021/42.010. Posible candidato ausente; no convertir este orden forzado en etiqueta de entrenamiento.',
 'Prueba de suficiencia del catálogo usando composiciones de fragmentos y contradicciones.',True)
record('E28','C02 C01','alta',
 'El producto 152.0621 encaja con C12H8+ y la diferencia 64.9792 con H2PO2 en composición, compatible con la eliminación de la parte fosforada de C02. La deshidratación a 199.0307 y el ajuste de precursor apoyan la misma opción.',
 'La resta de fórmulas no prueba si el mecanismo implica radicales o reordenamiento; no etiquetar una energía de enlace a partir de ello.',
 'Conservación elemental entre precursor y producto aun cuando la ruta excede cortes simples.')
record('E29','C10 C04 C03 C08','alta',
 '73.0468/73.0467 en ambas vistas es compatible con trimetilsililo. C10 tiene ese grupo y un núcleo lactónico compatible con pérdida de CO2 a 405.199. El precursor concuerda a 0.26 ppm, mientras otros candidatos que dan cobertura similar están a varios ppm.',
 'No usar 73 solo como identificador, porque puede ser fondo de siloxanos. Hay fragmentos aromáticos inespecíficos y diferencias entre instrumentos.',
 'Exigir coherencia entre ion organosilícico, fragmento grande y masa del precursor.')
record('E30','C02 C08 C04','alta',
 '42.9994 concuerda con BO2− y la serie 202.0676→187.0442→159.0495 tiene composiciones con B compatibles con C02, con errores de aproximadamente 0.2–0.5 mDa. C08 imita cobertura, pero su fragmento aminoazúcar C8H12NO5− estaría cerca de 202.0721, varios mDa por encima del pico dominante.',
 'Asignaciones de composición todavía requieren validación de mecanismo. No inferir robustez general para B de un solo ejemplo favorable.',
 'Boro retenido en varios fragmentos y masa exacta para deshacer empates de cobertura.')
