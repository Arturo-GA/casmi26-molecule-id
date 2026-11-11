from decisions import record

record('E01','C01 C02','alta',
 'El ion negativo 126.90391 es compatible con I− y domina el espectro. C01 contiene I y explica además 255.045, 285.917 y 299.921; su precursor está a 0.9 ppm.',
 'Solo hay dos candidatos; reconocer I no demuestra resolver isómeros y varios picos quedan sin explicación.',
 'Ion de elemento y fragmentos complementarios como evidencia conjunta.')
record('E02','C02 C01','alta',
 'Los productos 77.0417 y 125.0152 y la pérdida de aproximadamente 78.047 apoyan la separación de los grupos fenilo del óxido de fosfina C02. El producto 125.015 reaparece en otro instrumento y el precursor concuerda mejor.',
 'La vista de 130 eV tiene cobertura casi nula: no interpretar ausencia de fragmentos grandes como ausencia de fósforo. NCE nominal no es eV medido.',
 'Consistencia entre instrumentos y fragmentos que retienen P.')
record('E03','C02 C01','alta',
 'C02 explica el producto 153.98 dominante en dos vistas protonadas, además de 182.013 y 120.057. La vista sodiada es prácticamente idéntica para ambas estructuras y no decide. El doblete cercano a +1.997 Da es compatible con Cl.',
 'Misma fórmula y masa para ambos; la cobertura por dos cortes es permisiva y no valida la ruta exacta.',
 'Ponderar vistas que separan conectividades; no contar como voto independiente una vista empatada.')
record('E04','C15 C19 C03 C01 C17','baja',
 'La serie 98.097/70.066/58.066/42.034 es compatible con cationes nitrogenados alifáticos; C15 ofrece un grupo aminometilciclopentilo y buen ajuste de precursor. C19 contiene un anillo nitrogenado pero su error de masa es mayor. C17 encaja mejor en masa, sin señal específica de Si visible.',
 'Todos los picos son pequeños, una única vista con NH4 y energía en V. N puede proceder del aducto; la cobertura casi completa de flavonoides es inespecífica. Posible espectro poco informativo o interferido. No utilizar el conocimiento de que la muestra fue seleccionada por elementos raros para imponer C17.',
 'Detector de baja información y retención de átomos del aducto; separar ajuste de masa de evidencia estructural.',True)
record('E05','C27 C24 C22','alta',
 'C27 explica conjuntamente el producto 156.987, 123.032, 138.977 y 189.014. El ion 62.9453 concuerda con PS+ y 156.987 con C6H6OPS+, señales mucho más específicas que una cobertura aislada. Precursor a 0.05 ppm.',
 'Asignaciones de composición, no demostración experimental del mecanismo. Hay varios isóbaros cercanos que solo explican partes del espectro.',
 'Conservación del par P/S y compatibilidad conjunta de varias fórmulas de fragmentos.')
record('E06','C03 C01','alta',
 'C03 explica 303.093 y 320.120; su subestructura trifenilfosfonio es compatible con el producto 279.093 de composición C18H16OP+. La serie 303→275 pierde aproximadamente CO. El precursor favorece C03 frente a los candidatos a 9 ppm.',
 'Molécula con carga formal y radical: las rutas exactas requieren cautela. No basta asignar un pico aislado por masa.',
 'Subestructura organofosforada retenida y relaciones entre productos sucesivos.')
record('E07','C02 C01','alta',
 '126.90400 es compatible con I−; solo C02 contiene yodo y su masa está a 0.23 ppm. La pérdida 33.990 es compatible aproximadamente con H2S y existe un producto que retiene I en 217.946.',
 'Gran parte de la intensidad secundaria no se explica con dos cortes. La decisión es sencilla por la composición de los dos candidatos, no una prueba de resolución de isómeros.',
 'I− como filtro de composición, seguido de evidencia complementaria.')
