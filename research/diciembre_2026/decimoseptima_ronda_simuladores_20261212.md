# CASMI 2026, ronda 17: simuladores de espectro para filtrar candidatas generadas (12-dic-2026, ~05:15 UTC)

La pregunta: una vez que el VT fabrica derivados, ¿puede un simulador de espectro decidir cuáles de ellos son plausibles? Si puede, el corte de 8 deja de ser arbitrario.

## 1. ICEBERG 2.0 se publicó hace tres días

**Dato.** "Neural Spectral Prediction for Structure Elucidation with Tandem Mass Spectrometry", *Nature Methods*, 9-dic-2026. Lo nuevo frente a la versión anterior:
- usa la energía de colisión como entrada,
- atiende más a los fragmentos pequeños,
- cambia el entrenamiento para separar mejor la molécula correcta de sus parecidas estructurales,
- predice fragmentación de estructuras que no vio en entrenamiento.

Mejora el acierto en primer puesto un 15 % sobre la versión previa y llega a 92 % de acierto en el top-10 en sus pruebas. Fuentes: [nota del MIT](https://news.mit.edu/2026/better-way-to-identify-unknown-molecules-1209), [artículo](https://www.nature.com/articles/s41592-026-03376-4).

**Inferencia.** Hay que verificar qué versión son los paquetes `ahmedberatozer/casmi26-iceberg` y `casmi26-glacier` que el stack ya monta. Si fueran la 1.0, actualizar es una mejora de componente ya medida por sus autores. Eso lo puede comprobar experimentos en minutos y no requiere investigación nueva.

## 2. GLACIER, ocho veces más rápido y más preciso (arXiv 2606.29161)

**Dato.**
- 1,3 ms por espectro contra 10,8 ms de ICEBERG 2.0, un factor de 7,95.
- Top-1 en el reto de masa de MassSpecGym: 69,95 % con ajuste contrastivo, contra 63,95 % de ICEBERG 2.0. En el reto de fórmula: 49,88 % contra 44,35 %.
- Los autores dicen que el ajuste contrastivo está puesto "para distinguir isómeros", pero **no dan ninguna medición específica de isómeros**.
- Entrenado con NIST'20 y MassSpecGym.

**Inferencia, y es la advertencia de la ronda:** nadie ha publicado una medición de cuán bien estos simuladores separan **isómeros de posición**, que es exactamente lo que el bloque VT necesita. Las cifras altas de arriba son sobre pools de masa o fórmula, donde la mayoría de las rivales no son isómeros de posición del mismo esqueleto. Así que el éxito de la propuesta T-1 de abajo **no está predicho por la literatura**: hay que medirlo.

Y sobre el entrenamiento con NIST'20, los paquetes de Kaggle fueron autorizados por el anfitrión en la discusión 761105, así que lo que ya está montado es admisible. Cualquier peso nuevo que se traiga de fuera hay que verificarlo antes.

## 3. Hallazgo nuevo: el atlas PubChem de ICEBERG

**Dato.** En [iceberg-ms.mit.edu](https://iceberg-ms.mit.edu/) hay un atlas **precalculado** de espectros predichos para **91 424 208 estructuras únicas de PubChem**. Se descarga por fórmula y aducto, en `.mgf` o `.msp`, por un WebDAV de solo lectura en `/dav/public`. Las estructuras de NIST'23 están excluidas, explícitamente para evitar un conflicto de licencia.

**Inferencia.**
- Lo que resuelve: hoy el stack solo corre fragmentación sobre una ventana de candidatas, con un corte de 600. El atlas quita ese límite de cómputo, porque las predicciones ya están hechas. Se bajarían solo las fórmulas que nos interesan, no los 91 millones.
- Lo que **no** resuelve: es PubChem, así que no contiene derivados de clase 3. No ayuda al bloque VT. Ayuda al otro cuello de botella, el de CIeaD, donde 33 de 39 fallos ya estaban en los catálogos y el problema era de orden.
- **Bloqueo de cumplimiento, hay que decirlo claro:** la página **no declara licencia de los datos**. Las reglas exigen datos abiertos y divulgación. A dos días del cierre, yo no usaría un recurso sin licencia declarada sin preguntar antes al anfitrión. Lo dejo registrado como oportunidad para después, no como acción.
- No pude verificarlo desde aquí: la red de esta sesión bloquea ese host. Las cifras son de la propia página.

## 4. GEMS, la idea correcta pero sin código (arXiv 2610.23617)

**Dato.** GEMS parte de candidatas con la misma fórmula y las refina con ediciones de dos enlaces que conservan la fórmula y la valencia, guiadas por una política neuronal y por la huella que predice un MIST congelado.
- Hit@1 / Hit@10: 29,64 % / 50,81 % en NPLIB1 y 30,22 % / 41,33 % en MassSpecGym.
- **Refinar la salida de un generador la mejora mucho:** las semillas de FRIGID pasan de 20,42 % a 28,02 % de Hit@1.
- Tarda 3,3 minutos de punta a punta en NPLIB1, con una H100.
- **El código y los pesos no están publicados**; los autores dicen que los liberarán al publicarse.

**Inferencia.** Es la confirmación más fuerte de que "generar y después refinar con el espectro" funciona, con una ganancia de 7,6 puntos sobre las mismas semillas. Pero sin pesos no se puede usar antes del 14-dic. Queda como la línea a seguir si hay otra edición.

## Propuesta medible

**T-1, elegir el bloque VT con el simulador que ya está montado.** Es la Q-2 de la ronda 12, que se había dejado de lado, y ahora tiene un argumento concreto.

- **Qué:** puntuar con ICEBERG o GLACIER, los que el notebook ya carga, los 50 primeros derivados del VT, y elegir el bloque de 8 por z(VT) + w·z(sim), con w elegido en una mitad del panel y confirmado en la otra.
- **Por qué debería alcanzar:** de las tres conectividades correctas que el VT ya fabricó en Rypar, las dos que se pierden estaban en las posiciones **10 y 16** de las opciones nuevas. El simulador no tiene que acertar de cero: solo tiene que subir dos candidatas unos pocos puestos.
- **Medición:** panel enmascarado. Informar aparte cuántas de las verdades enmascaradas sube el simulador y cuántas baja.
- **Criterio de éxito:** más verdades enmascaradas dentro del bloque de 8 que con el orden actual del VT, y ΔMRR > 0 con IC95 que no cruce 0.
- **Costo:** medio. A 1,3 ms por espectro con GLACIER, 400 consultas por 50 derivados por 3 energías son unos 80 000 espectros, menos de dos minutos de GPU. El trabajo está en instrumentar la llamada, no en el cómputo.
- **Riesgo que hay que declarar:** ningún trabajo publicado mide la separación de isómeros de posición, así que esto puede salir nulo. Si sale nulo, es un resultado útil: cierra la vía del simulador para el VT y deja la puerta R-2 como el único camino.

**No propongo** el atlas PubChem hasta que su licencia esté clara, ni GEMS, que no tiene pesos.
