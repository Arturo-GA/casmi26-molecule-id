from decisions import record
record('B01','C21 C12 C10','baja',
    'Las etiquetas Quattro_QQQ:10/25/40eV permiten recuperar el orden de energía. A10eV, 365→347→329→311 es compatible a masa nominal con pérdidas sucesivas de agua; a mayor energía predominan fragmentos hidrocarbonados pequeños. Esto favorece candidatos oxigenados policíclicos frente a las numerosas moléculas nitrogenadas con una sola O. C21 ofrece tres OH y un núcleo esteroideo; C12 también ofrece una estructura policíclica oxigenada; C10 es menos compacto y contiene metoxi/ácido.',
    'Los m/z, por ejemplo93.277, son incompatibles con una interpretación de masa exacta ordinaria; la cobertura de fragmentos a0.005Da no es fiable aquí. Las pérdidas de agua y fragmentos pequeños no distinguen inequívocamente C21/C12; la elección de C21 es tentativa.',
    'Recuperar energía desde instrument_type y adaptar tolerancia/resolución antes de interpretar coincidencias.',True)
record('B02','C07 C34 C13 C33 C36 C28','baja',
    '161.097 domina a20eV; 182.098 y208.078 apoyan dos mitades estructurales de las ureas con arilmorfolina fluorada. Los candidatos C07/C34 conservan esas señales y explican más intensidad que los isómeros con ciclobutoxi. Al subir energía aumentan91/105/107 y disminuye161, compatible con fragmentación secundaria aromática. Prioridad a la evidencia de baja energía.',
    'C07 yC34 sólo cambian la posición del F, con coberturas prácticamente idénticas. La preferencia por C07 usa desempate por identificador aleatorio; no hay evidencia suficiente de regioquímica. Parte de133.066 queda sin explicar por el fragmentador simple.',
    'Separar identificación de subestructuras de la posición de sustituyentes; conservar empate entre regioisómeros.',True)
