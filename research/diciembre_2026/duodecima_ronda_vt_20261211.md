# CASMI 2026, duodécima ronda: candidatos fuera de PubChem y un panel que se parezca al test oculto (11-dic-2026, ~22:00 UTC)

## Corrección de rumbo (dato)

| Variante | Público |
|---|---:|
| 0,532 base | 0,532 |
| Sin STRAT | 0,529 y 0,528 |
| Sin VT ni STRAT | 0,483 y 0,478 |

**Lectura:**
- El nivel virtual (VT) vale unos **+0,05 en el público**, aunque en nuestros paneles restaba −0,030. Nuestros paneles son de clase 2: la verdad está en PubChem o COCONUT. El test oculto tiene muchos derivados de productos naturales que no están en ningún catálogo, y solo VT los puede proponer.
- **Mi poda por etapas estaba bien medida, pero en un panel que no representa el test.** Las conclusiones sobre etapas que actúan en clase 3 (VT, y probablemente también STRAT, que actúa en el "grupo débil" sin biblioteca) no se transfieren. Tomé nota: cualquier propuesta de esta ronda se valida en un panel con clase 3 construida a propósito.
- **Cuantificación aproximada (inferencia):** +0,05 sobre 124 moléculas públicas equivale a unos 6 primeros puestos, o a 12 segundos puestos, que vienen de VT. Si la proporción es igual en el privado, VT está detrás de unos 13 primeros puestos en el privado. Mejorarlo un 20 % valdría unos +0,01, más que cualquier otra cosa medida esta semana.

## Q-1. Panel de derivados enmascarados: validación con clase 3 construida (CPU, medio día)

**Idea:** convertir moléculas de clase 2 de nuestros paneles en clase 3 artificial, borrando la verdad de todos los catálogos, cuando la verdad es un **derivado de un paso** de otra candidata del pool. Así la verdad solo se puede alcanzar como lo hace en el test oculto: generándola.

**Cómo:**
1. Para cada consulta de las 357 + NP-250 con verdad T, buscar en el pool de candidatos de 0,531 un padre P tal que T = P + una transformación del catálogo de VT (hidroxilación, O-metilación, glicosilación con hexosa/desoxihexosa/pentosa, acetilación, prenilación, etc.).
   - Comprobación rápida: diferencia de fórmula T − P dentro de la lista de transformaciones de VT y MCS(T, P) ≥ los átomos pesados de P.
2. Quitar T (por InChIKey14) del pool, de la ventana de PubChem, de COCONUT y de cualquier tabla de candidatos que alimente la base. P se deja.
3. Correr VT y lo que viene después sobre esas consultas enmascaradas. En la réplica de RunPod basta con la parte desde la celda 33.
4. Métricas:
   - recall@8 de T dentro del bloque VT;
   - puesto final de T;
   - ΔMRR de cada variante de VT frente a la VT nativa.

**Lo que da:** un panel de 50–150 consultas, según cuántas verdades sean derivados de un paso de otro miembro del pool, donde se puede medir peso, tamaño de bloque, posición de inserción y puntuación de VT sin gastar envíos.

**Control obligatorio:** las mismas consultas sin enmascarar, para comprobar que una variante que mejora la clase 3 artificial no rompe la clase 2.

**Objeción más fuerte:**
- Los derivados artificiales tienen al padre en el pool por construcción. En el test oculto puede que el padre tampoco esté.
- El panel sobreestima lo alcanzable. Sirve para comparar variantes de VT entre sí, no para estimar el puntaje.

## Q-2. Puntuar los candidatos VT con FRNet (y con MIST/ICEBERG como desempate)

**Dato:**
- VT puntúa con ajuste de huella + prior de ruta.
- Exp14 mostró que MIST con la fórmula de la base puso a tomentone B (VT, puesto 10) primero entre sus competidores, y que con el espectro de otra molécula caía al puesto 48.
- FRNet es nuestro mejor puntuador espectral en la cabeza: +12/−4 primeros en 357.

**Cómo:**
1. Para cada consulta donde VT actúa, tomar los top-50 VT (en vez de los 8 que hoy entran) y puntuarlos con los logits de FRNet. FRNet acepta cualquier SMILES porque anota fragmentos sobre el grafo.
2. Elegir el bloque de 8 por una combinación z(VT) + w·z(FRNet).
3. Medir en Q-1. Después, una sola variante en el público con w elegido en Q-1.

**Criterio:** recall@8 y ΔMRR en Q-1 con IC > 0, sin pérdidas en el control sin enmascarar.

**Coste:** inferencia de FRNet sobre unas 50 × (consultas con VT) estructuras, del orden de minutos en la 4090.

## Q-3. Elegir las transformaciones de VT a partir de los datos de Enveda (CPU, 2–3 h)

"Más derivados" aumenta el ruido si se agregan transformaciones raras.

**Cómo:**
1. En train.parquet (Enveda-180), para cada estructura buscar su vecino más parecido en PubChem/COCONUT que esté a un paso.
2. Tabular la diferencia de fórmula y la transformación.
3. Activar en VT solo las transformaciones frecuentes, incluidos los pares de dos pasos más comunes (por ejemplo, glicósido + acetilo o metilo + hidroxilo), con prior proporcional a su frecuencia.

**Objeción:** EXP95 (más padres) dio negativo. Aquí cambia la lista de transformaciones, no la de padres. Debe pasar Q-1 antes de enviarse.

## Q-4. Posición del bloque VT según la confianza de la base

Con más clase 3 en el test, la VT debería entrar más arriba cuando la base no tiene evidencia:
- sin biblioteca;
- margen bajo;
- el mejor candidato de catálogo con puntaje espectral FRNet bajo.

**Cómo:** regla de dos niveles. Si no hay biblioteca y el logit FRNet del líder de catálogo está bajo un umbral, el mejor VT (según Q-2) va al puesto 1 o 2. Si no, se queda como hoy.

**Criterio:** en Q-1 y en el control sin enmascarar, primeros puestos netos ≥ +3 sumando los dos. En el control sin enmascarar, ninguna pérdida.

## Orden sugerido

1. Q-1 primero: sin un panel con clase 3, todo lo demás se decide a ciegas con el público.
2. Después Q-2 y Q-4, que son los de más potencial.
3. Q-3 en paralelo, en CPU.
