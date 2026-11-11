R71. Comparación de doce fichas espectrales públicas sin conexión

El catálogo se diseñó con nombres propuestos después de inspeccionar este panel.
El resultado mide si un comparador puede aplicar fuera de línea esas fichas a
consultas independientes del nombre del archivo. Estimar generalización exige
otro panel y un catálogo construido con independencia de las consultas.

cards.json guarda el nombre, la masa neutra, la fórmula, el SMILES, la clave de
la métrica, el CID y las fuentes de cada ficha. El coordinador verificó y
proporcionó los productos y sus fuentes. build_cards.py toma sólo la estructura
y la masa de las copias de PubChem ya archivadas. Las doce listas de productos
están transcritas con la precisión especificada en cada ficha. Revisar las
fuentes correspondientes en cards.json para condiciones experimentales.

Se consulta cada espectro positivo [M+H]+ por separado. Se resta 1.007276466621
Da al precursor, luego se compara la masa neutra medida con la publicada con
una tolerancia de 10 ppm. En ese mismo espectro, la intensidad de cada ion de
la ficha debe superar estrictamente el 1% de la intensidad máxima observada.
Para productos publicados con cero, uno, dos o tres decimales se permiten
respectivamente diferencias de 0.5, 0.06, 0.01 y 0.003 Da. Todas las ventanas
de una ficha están separadas. Si varios picos de la consulta cumplen una
ventana, se informa el de menor diferencia de masa y, en empate, el más intenso.
Una consulta recibe nombre cuando exactamente una ficha cumple todos los
criterios en uno o más espectros. El resultado registra abstención en cualquier
otro caso. Se conservan los productos observados, intensidad relativa, error
del precursor e índice de los espectros con coincidencia.

matcher.py requiere sólo Python estándar y el archivo cards.json. Ejemplo de
entrada nueva: python matcher.py consulta.json --cards cards.json
consulta.json contiene una lista spectra. Cada espectro debe proporcionar
adduct, ionization_mode, precursor_mz, ms2_mzs y ms2_normalized_intensities.
El comparador acepta consultas de cualquier procedencia con ese formato.

Orden de ejecución: construir las fichas, probar sobre observaciones sintéticas,
congelar reglas y hashes en FREEZE.json, aplicar a los espectros observados
con apply_frozen.py. El adaptador añade el código Axx y hash de archivo a la
salida después de efectuar la comparación. La evaluación con respuestas queda
en manos del custodio. Las elecciones manuales siguen congeladas por separado.
