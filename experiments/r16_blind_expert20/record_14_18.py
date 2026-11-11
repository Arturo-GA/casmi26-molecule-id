from decisions import record
record('B14','C01 C04 C03 C05 C02','baja',
    'La serie de iones pequeños insaturados/oxigenados favorece provisionalmente estructuras aromáticasC01/C04 frente al organoestaño y conjugados peptídicosC03/C05. C01 ofrece un sistema aromático más conjugado y algunas coincidencias191/187.',
    'La señal principal233.078 y varias masas intensas no tienen una ruta convincente; la cobertura es sólo10%. No hay evidencia suficiente para una identificación exacta. Es posible que falte la respuesta en el catálogo, que haya problemas de adquisición o que el fragmentador sea insuficiente; no se puede elegir una de esas causas todavía.',
    'Detectar incompatibilidad global antes de forzar una identidad; evaluar catálogo y calidad en la validación.',True)
record('B15','C08 C03 C13 C05 C17 C12 C11 C07 C04','baja',
    'La masa precursora concuerda mejor conC20H28O2 que conC16H24N6 y la serie pequeña insaturada podría provenir de un terpenoide policíclico. C08 es una hipótesis tentativa de núcleo esteroideo con dienona;C03/C13 son alternativas policíclicas.',
    'La masa169.0837 y otras señales no se ajustan bien a composicionesCHO ni a cortes sencillos; ninguna estructura aporta una explicación satisfactoria. La preferencia de fórmula por precursor no resuelve ese conflicto. No afirmaría reconocer este caso.',
    'Marcar evidencia contradictoria/posible ausencia del candidato y revisar precisión de fragmentos.',True)
record('B16','C05 C29 C07 C20 C10 C25','alta',
    '223.145 domina a20eV y98.061 domina a60eV. C05 explica ambas mitades y la pérdida68.0625 desde el precursor es compatible conC5H8 del sustituyente ciclopropiletilo unido al heterociclo. Esa eliminación temprana y el acil-pirrolidinio98 apoyan la conectividadC05 sobre alternativas con masas parecidas. Cobertura97–99% en vistas bajas/medias.',
    'Las pérdidas secundarias180/126 pueden necesitar reordenamientos. C29 también explica bastante intensidad, pero su explicación de223 requiere más cortes y una conectividad diferente.',
    'Priorizar pérdidas tempranas del sustituyente y transición de intensidad entre energías.')
record('B17','C08 C01 C06 C03','alta',
    '172.087 y247.0827 son mitades complementarias deC08.172.087→155.0603 concuerda con pérdidaNH3 y172.087→145.076 conHCN, compatibles con su región amino-bipiridínica. Las fórmulas C10H10N3 yC11H11N4O3 ajustan los dos iones principales con error submilidalton.',
    'C01 también figura como coincidencia a0.005Da, pero sus composiciones con azufre ajustan peor las masas exactas y explican peor la secuenciaNH3/HCN. No todas las señales están asignadas.',
    'Usar residuo de masa exacta por fragmento y pérdidas complementarias, no sólo un indicador booleano de coincidencia.')
record('B18','C03 C09 C06 C02','alta',
    'La pérdida147.0533 hasta327.119 concuerda con ácido glutámico, presente enC03. El ion120.0445 es compatible con un fragmento aminobenzoilo;208/180/166 apoyan la región heterocíclica nitrogenada. C03 reúne glutamato, aminobenzoilo y heterociclo; explica88% de la intensidad.',
    'C09 también contiene un residuo glutamato y explica varias masas con dos cortes, pero no reúne el mismo conjunto heterocíclico. La energía es una rampaNCE y no permite inferir un umbral de ruptura preciso.',
    'Identificar bloques funcionales por pérdidas de residuos y confirmar con una segunda región de la molécula.')
