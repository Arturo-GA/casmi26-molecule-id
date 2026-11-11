from decisions import record

record('B21','C08 C05 C03','media',
 'A 40 eV domina 210.055; al subir a 60/80 eV domina 154.064. La secuencia aproximada 210 -> 182 -> 154 sugiere pérdidas sucesivas de CO. C08 ofrece un enlace éster entre unidades aromáticas oxigenadas y explica varios fragmentos con un corte.',
 'El aducto es sodio y no he establecido la carga ni una fórmula inequívoca de cada producto. Algunas fórmulas nitrogenadas ajustan mejor masas individuales. No basta la cobertura permisiva para demostrar el mecanismo.',
 'Aprender transiciones de intensidad con energía y tratar explícitamente la retención o pérdida del aducto.')
record('B22','C03 C04 C01 C05','baja',
 'El pico dominante 130.0653 es compatible con C9H8N+, una unidad indólica que C03 y C04 liberan por la unión al sustituyente terpénico. 103.0543 admite la pérdida de HCN desde esa unidad.',
 'C03 y C04 difieren en la posición del doble enlace del esqueleto terpénico; los fragmentos mostrados no resuelven esa posición. Primero C03 solo por desempate de identificador aleatorio, no por evidencia de isomería.',
 'Separar certeza de familia indólica de certeza del isómero concreto.',True)
record('B23','C03 C02 C04 C01','baja',
 'Entre los cuatro candidatos, C03 tiene el apoyo parcial más consistente en los dos espectros de sodio, alrededor de 328/327 y 301. Su estructura contiene unidades aromáticas conectadas por ésteres.',
 'Los picos dominantes no tienen explicación convincente; aparecen pérdidas anómalas de 3.86 y 1.86 Da y masas como 106.533. No interpreto esas señales como una identificación. La prioridad es solo una hipótesis débil y el espectro positivo no la valida.',
 'Detección de espectros contaminados, anotación de aducto errónea o adquisición insuficiente antes de reranquear.',True)
record('B24','C01 C14 C08','alta',
 'La pérdida 72.058 se repite en positivo (431 -> 359) y negativo (429 -> 357), compatible con C4H8O y el sustituyente hidroxialcoxi de C01. La pérdida adicional de aproximadamente 20.006 Da (359 -> 339; 357 -> 337) concuerda con HF y su grupo fluorado. Ambos equipos positivos repiten los productos principales.',
 'No asigno todos los productos, particularmente 302/282 y 91. La coherencia entre polaridades y el sustituyente que admite la primera pérdida pesa más que coincidencias de fragmentos pequeños.',
 'Pérdidas neutrales compartidas entre polaridades y trayectorias sucesivas que discriminan sustituyentes.')
record('B25','C15 C12 C01','alta',
 '209.0977 encaja con C15H13O-; la pérdida complementaria 170.073 encaja con C12H10O. Ambos corresponden a la ruptura entre las unidades fenol/bifenilo de C15. 379 -> 363 también admite pérdida de CH4 desde el puente dimetilado.',
 'Hay picos menores de aspecto anómalo y 325.184 no queda explicado. Las asignaciones de fórmula son hipótesis y no una medición de conectividad independiente.',
 'Exigir simultáneamente fórmula de fragmento, pérdida complementaria y subestructura capaz de producir ambos.')
record('B26','C03 C04 C01 C02','alta',
 'C03 ajusta el precursor a 0.14 ppm, frente a -6.63/-9.92 ppm. La serie 349.15489, 307.14411, 321.15990 y 335.13919 ajusta fórmulas con dos nitrógenos y 2-3 oxígenos con errores inferiores a 0.3 mDa. La pérdida inicial 120.0421 es compatible con C4H8O4 desde sus grupos oxigenados; 206.0445 admite C10H8NO4+, que exige cuatro oxígenos y favorece C03.',
 'La molécula es policíclica y el calculador de dos cortes explica poco. Estas fórmulas no establecen el mecanismo detallado y algunos candidatos permiten fórmulas alternativas con Cl o S.',
 'Usar consistencia de error de masa y balance elemental en varios productos, aunque su formación necesite más de dos cortes.')
record('B27','C05 C03 C04','alta',
 '238.0860 ajusta C15H12NO2+ a +0.26 mDa; 196.07569, 162.05490 y 168.08081 también ajustan productos nitrogenados con errores próximos a cero. La fórmula sin nitrógeno de C03 requiere errores sistemáticos de -2.4 a -2.7 mDa. C05 contiene dos unidades aromáticas nitrogenadas separables por el centro metínico: el producto complementario 344.10799 admite C22H15FNO2+. Los productos 238/236/260 concuerdan entre H+, H- y Na+.',
 'C03 tiene mayor cobertura mecánica por coincidencias dentro de la ventana amplia y es una alternativa explícita. La decisión usa composición y precisión de masa, no el número bruto de coincidencias.',
 'Puntuar fórmulas de productos y pares complementarios con errores de masa, penalizando coincidencias permisivas de fórmulas diferentes.')
record('B28','C08 C14 C04','alta',
 'A 20 eV el producto 251.04681 ajusta C12H12O4P+ y la pérdida 140.1565 es C10H20; juntos corresponden al fosfato de difenilo con cadena alquílica de C08. A energías mayores crecen 77 y 95, compatibles con los grupos fenilo/fenoxi. 233.0363 es coherente con deshidratación del producto de 251.',
 '77 por sí solo es muy inespecífico y favorece varios candidatos. La evidencia decisiva es el producto grande a baja energía y la pérdida complementaria.',
 'Dar mayor peso estructural a productos grandes a baja energía, reservando los pequeños para confirmar la trayectoria.')
record('B29','C03 C05 C08','baja',
 'Las pérdidas 17.0266 y 34.0536 corresponden a una y dos moléculas de NH3. La pérdida 42.0216 es compatible con CH2N2. Son coherentes con los dos grupos guanidina de C03/C05; ambos cubren los productos observados.',
 'No hay evidencia suficiente para decidir la posición de los cloros. C03 precede a C05 únicamente por el identificador aleatorio y no por una identificación del isómero.',
 'Detectar clases de equivalencia espectral y evitar confundir identificación de grupos funcionales con resolución de isómeros.',True)
record('B30','C01 C05 C04','media',
 '491.1759 -> 197.0810 pierde 294.0949 Da, compatible con hexosa más pentosa residuales; C01 contiene esa pareja de azúcares. El producto 197.0810 admite C10H13O4+ y pierde agua hasta 179.0700. Se repite en dos adquisiciones y 127/125 también conecta polaridades.',
 'Muchos picos intensos no tienen una explicación elemental limpia para C01, incluidos 417.211 y varias masas bajas con defecto extraño. Puede haber contaminación o mezcla; no uso esas señales para fingir una certeza alta.',
 'Integrar pérdidas de azúcares y reproducción entre vistas, con un control de calidad que permita ignorar interferencias justificadamente.')
