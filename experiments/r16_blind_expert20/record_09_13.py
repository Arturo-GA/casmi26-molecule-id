from decisions import record
record('B09','C08 C05 C07 C09','media',
    'C08 es el candidato con mejor explicación conjunta:228.162→211.136 concuerda con pérdida deNH3 y211.136→191.129 conHF. Las composiciones C10H19FN5/C10H16FN4/C10H15N4 son compatibles con su mitad amino-fluorada.71.990 y99.985 admitenC2H2NS yC3H2NOS, compatibles con su región tiazólica.',
    '257.019 es intenso y no encuentro una ruta química sencilla desdeC08; algunas fórmulas matemáticamente admisibles para ese ion son inverosímiles. Por esa contradicción la confianza es media pese al apoyo de varias señales, y no alta.',
    'Usar redes de pérdidas NH3/HF/CO y registrar intensidad contradictoria; no aceptar sólo asignaciones elementales matemáticas.')
record('B10','C04 C01 C02 C03','media',
    'La vista Orbitrap protonada contiene series hidrocarbonadas91/105/131/145 compatibles con el sistema poliinsaturadoC04. C04 explica más de la mitad de esa intensidad; los núcleos policíclicos aminadosC01/C02 y la cadena saturada azufradaC03 son menos consistentes. La vista sódica apenas distingue candidatos.',
    'Los espectrosQTOF contienen masas desplazadas y casi ninguna coincidencia estricta, por lo que no los trato como evidencia negativa fiable.235.148 queda sin una explicación satisfactoria. No puedo confirmar estereoquímica ni todas las rutas del polieno.',
    'Ponderar calidad y calibración por vista antes de fusionar instrumentos/aductos.')
record('B11','C10 C35 C16 C14','baja',
    'Las pérdidas de15.022 y30.047 sugieren eliminaciones de grupos metilo;133.065 es compatible conC9H9O, favoreciendo los bisfenoles con puentes dimetiladosC10/C35. Ambos tienen además la masa precursora más cercana. Esta explicación funcional es más coherente que la cobertura alta de candidatos ricos enN obtenida con cortes/H flexibles.',
    'Sólo hay5–6 picos por vista. C10/C35 cambian la posición de sustitución del anillo central y producen las mismas masas; el ordenC10 antes deC35 es un desempate porID aleatorio, no una inferencia de regioquímica.',
    'Separar identificación de motivo bisfenólico de la regioquímica y reconocer espectros poco informativos.',True)
record('B12','C04 C01 C03 C02','alta',
    '86.097 es compatible con un iminio de la dietilamina;86.0605 corresponde a una composición oxigenada distinta, coherente con la morfolina.112.113/96.082 y la conectividad piperidina-sulfonamida completan el apoyo aC04. La coexistencia de los dos iones de masa nominal86 distingue grupos que una representación de masas enteras confundiría.',
    'Sólo se observa una energía alta y una polaridad. Parte de84.045 puede requerir fragmentación secundaria; no asigno cada pico ni tomo77% de cobertura como probabilidad.',
    'Conservar masa exacta y composiciones distintas de fragmentos con la misma masa nominal.')
record('B13','C14 C10 C08 C32 C26 C11 C23 C29','baja',
    'La combinación134.094 con fragmentos aromáticos91/79/77 favorece una región fenilalquilamina.112.073 junto con70/84 es compatible con fragmentación de la mitad aminoalifática;C14 permite separar esas dos regiones. C10/C08 son alternativas con buena cobertura yC32 comparte otra fenilalquilamina. La vista sódica no discrimina.',
    'No he reconstruido una ruta única que explique148/134/112; la prioridadC14 es tentativa y contradice el orden que daría sólo la cobertura. Los QTOF muestran pequeños desplazamientos y muchos iones pequeños compartidos. Existe riesgo de sobreinterpretar cadenas flexibles.',
    'Combinar fragmentos complementarios con conectividad; detectar casos donde faltan precursores intermedios.',True)
