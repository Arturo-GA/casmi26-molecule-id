# CASMI 2026, segunda ronda: tres huecos abiertos (9-dic-2026, ~21:30 UTC)

Esta ronda es solo investigación: no se lanzó ningún notebook ni envío. Se revisó antes lo ya hecho en la rama `exp/sesion-8-dic`: EXP86 (hermanas), guarda de alcaloides (+0,0012) y `investigacion_huecos_negativo_alcaloides.md` (reglas de flavonoides, ácidos clorogénicos e isoquinolinas, más MSnLib). Lo de esos archivos no se repite aquí.

Resumen honesto: de los tres huecos, solo el de las hermanas tiene un mecanismo concreto con techo medido. El de modo negativo tiene una idea razonable. Para los alcaloides no encontré nada que valga los días que quedan.

---

## Hueco A. Hermanas: el puntuador que le falta a EXP86

EXP86 mostró que hay techo (16 omisiones con padre correcto; con el top-5 de la hermana se cubren 7 de 37 y el control da 0). Lo que falta es ordenar a los hijos: FRNet da −inf en 3 de 7 casos.

### A1. Puntaje de localización del sitio con el par de espectros reales (Ascore / ModiFinder) — recomendada
- **Fuentes:**
  - ModiFinder ([bioRxiv 2024](https://www.biorxiv.org/content/10.1101/2024.02.17.580849.full.pdf), [PyPI `modifinder`](https://pypi.org/project/modifinder/), [tesis UCR 2025](https://escholarship.org/content/qt57j8j38k/qt57j8j38k.pdf)) acierta el sitio mejor que el azar en ~80 % de 12.909 pares [M+H]+. Una línea base con CFM-ID rinde peor que el azar, una pista de que los simuladores no sirven para esto.
  - Proteómica: localización de fosfositios con Ascore y MD-score ([Savitski 2010](https://pmc.ncbi.nlm.nih.gov/articles/PMC3033680)), calibrada con una tasa de falsa localización.
- **Mecanismo:** se fragmenta el padre X (rotura de 1 a 2 enlaces) y se asignan subestructuras a los picos del espectro de la hermana. Para cada hijo Y (modificación en el átomo k):
  - se predice qué fragmentos se desplazan en +Δm y cuáles no;
  - se cuentan los picos de la consulta que lo confirman: los "iones determinantes de sitio", que distinguen el sitio k de los demás;
  - el puntaje del hijo es el log-cociente binomial frente al mejor sitio alternativo (MD-score).
  Usa los dos espectros reales del mismo instrumento, así que no hereda el desplazamiento de dominio de ICEBERG y FRNet.
- **Por qué podría mover el MRR:** va justo al cuello de botella de EXP86 (ordenar el pool) y a los regioisómeros (hidroxilos, glicosilos, metoxilos), que son el error típico en productos naturales.
- **Costo:** 1,5 a 2 días en CPU. Se puede reimplementar en RDKit sin depender de ModiFinder, cuya licencia es académica de UCR (revisarla si se usa el paquete). Se valida con los 7 casos cubiertos de EXP86 y con el control de hermana al azar.
- **Objeción más fuerte:** solo ordena bien si el padre es correcto, y la hermana de una omisión suele estar mal. Con un padre equivocado, el puntaje elige el "mejor sitio" de una estructura falsa. Además, los productos naturales tienen pocos iones determinantes de sitio (no hay series b/y como en péptidos). Techo realista: los 7 de 37, quizá 2 a 4 pasarían a la cabeza en 294 consultas, un ΔMRR de +0,003 a +0,007 en panel. Poco, pero es el único rescate de clase 3 con techo demostrado.

### A2. Inferencia conjunta sobre el par (MRF) para errores correlacionados
- **Fuentes:** no encontré ningún trabajo que haga propagación de creencias con candidatos estructurales y consistencia por modificación. Lo más cercano es NAP ([PMC5927460](https://pmc.ncbi.nlm.nih.gov/articles/PMC5927460/), consenso por Tanimoto: mediana de 5 → 2) y SNAP-MS ([PMC9852437](https://pmc.ncbi.nlm.nih.gov/articles/PMC9852437), a nivel de familia).
- **Mecanismo:** se puntúa el par (p para la hermana, c para la consulta) con unario(p) + unario(c) + A1(c | p, par de espectros), exigiendo c = p + modificación. A diferencia de la "promoción coherente" de EXP86, la arista no es un bonus fijo sino A1, que depende de los espectros. Así, dos candidatos falsos pero mutuamente consistentes solo ganan si los picos desplazados también encajan.
- **Costo:** medio día encima de A1.
- **Objeción:** con errores correlacionados y unarios débiles, la consistencia puede reforzar un par de errores. EXP86 ya vio precisión baja (2 a 3 aciertos por cada 16 a 18 cambios). Solo vale si A1 por sí solo ya separa.

---

## Hueco B. Moléculas con solo modo negativo (~16 %)

Diagnóstico: ICEBERG y GLACIER se entrenaron con MassSpecGym, que tiene cero espectros negativos (exp69). Por eso las capas fuertes no ven a estas moléculas.

### B1. Hermanas entre polaridades con MS2DeepScore 2.0 (cross-ion-mode) — recomendada si se hace A1
- **Fuente:** [de Jonge et al., bioRxiv 2024](https://www.biorxiv.org/content/10.1101/2024.03.25.586580.full.pdf). Predice similitud estructural entre un espectro negativo y uno positivo. Se entrenó con GNPS, MassBank, MoNA y MSnLib (519.580 espectros positivos y 145.594 negativos). En el ejemplo del artículo da 0,7 entre modos, frente a 0,3 con coseno modificado. Pesos en Zenodo (doi 10.5281/zenodo.12628368) y paquete `ms2deepscore` en PyPI.
- **Mecanismo, en dos usos:**
  - (a) Buscar análogos de la consulta negativa en la biblioteca positiva, que es más grande, y propagar sus candidatos.
  - (b) **Lo nuevo:** buscar hermanas de la consulta negativa entre las moléculas positivas del propio test. EXP86 exige el mismo aducto, así que una molécula con solo [M-H]- nunca tiene hermana. Con el puente entre polaridades, sí, y luego se aplica A1 en positivo sobre la hermana.
- **Costo:** 1 día. Hay que subir los pesos como dataset; la inferencia en CPU tarda segundos por espectro.
- **Objeción más fuerte:** mide parecido estructural, no identidad, y casi no da valores por encima de 0,9 entre modos. Sirve para encontrar la familia, no el isómero. También hay que confirmar que los datos de GNPS usados no incluyan la biblioteca derivada de NIST. El anfitrión permitió GNPS-NIST14-MATCHES en el hilo 750330, pero conviene leer la lista exacta de la ficha de Zenodo antes de enviar.

### B2. Normalización de aductos negativos (comprobación de una hora)
- **Fuente:** el cloruro se pierde como HCl y deja [M-H]- ([Analyst 2026](https://pubs.rsc.org/en/content/articlehtml/2026/an/d6an00268d), solo disacáridos).
- **Acción:** confirmar si el pipeline 0,531 trata [M+Cl]- y [M+CH2O2-H]- como [M-H]- (restando HCl o HCOOH) antes de aplicar FRNet e ISDB. Si ya lo hace, se descarta. Si no, es una ganancia gratis de cobertura.
- **Objeción:** probablemente ya está resuelto en la ventana de masas. El efecto sobre el orden es desconocido.

### Descartadas
- **FIORA-OS** (MSnLib, sin NIST, con [M-H]-; [artículo](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11889238/)): la copia del README que leí dice que los pesos abiertos aún no están publicados (podría estar desactualizada; comprobar en el repo). Reentrenar no entra en 4 días. El FIORA por defecto se entrenó con NIST'17: prohibido.
- **CFM-ID 4 negativo:** ya lo usa ISDB.
- **Huella negativa entrenada con MSnLib:** 8 GB de datos y entrenamiento nuevo, fuera de plazo.
- **Restricción del sitio ácido** (desprotonación en el carboxilo antes que en el fenol): no hay ninguna fuente que la mida. Es especulación.

---

## Hueco C. Alcaloides (~24 % de Enveda): no encontré una señal que valga los días restantes

- **Fragmentación dirigida por carga** (sitio de protonación con MolGpKa o Uni-pKa; crédito solo a fragmentos que retienen el N): nadie midió ganancias de ranking ([PyFragMS](https://pmc.ncbi.nlm.nih.gov/articles/PMC8945079) lo propone sin medirlo; CIDMD, [PMC11492810](https://pmc.ncbi.nlm.nih.gov/articles/PMC11492810), cuesta ~123 h de GPU por protómero). En alcaloides terciarios el N básico suele ser el mismo en todos los isómeros, así que no los separa, y la guarda de N básico ya existe.
- **Razón de iones entre energías** (toxicología forense: 94 a 100 % en isómeros posicionales simples con 3 voltajes, [PMC8968871](https://pmc.ncbi.nlm.nih.gov/articles/PMC8968871)): ahí el modelo se entrena por familia con estándares. E3 (dirección de energía), R1 y Exp13 ya probaron energías sin mejora. Descartada.
- **Prior biosintético por precursor** (Trp, Tyr, Orn/Lys): los isómeros del mismo esqueleto comparten ruta, y ya hay priors de NP y de taxonomía. Descartada.
- **Recomendación:** aceptar el empate en alcaloides y usar el tiempo en A1 y B1, que también cubren alcaloides cuando hay hermanas.

---

## Orden sugerido para el hilo de experimentos
1. **A1** (puntaje de localización con el par de espectros) sobre el pool de EXP86, con control de hermana al azar. Criterio: al menos 2 hijos correctos en la cabeza por encima del control, sin pérdidas.
2. Si A1 separa: **B1** para dar hermanas a las moléculas con solo modo negativo, y **A2** como variante.
3. **B2** como comprobación de una hora en cualquier momento.

Advertencia de tamaño: aunque todo funcione, el techo en panel es de unas milésimas de MRR (+0,003 a +0,01). En el privado (~276 moléculas) cada rescate en cabeza vale ~0,002 a 0,004, y tiene sentido sobre todo si el privado está cargado de clase 3, que es la hipótesis del primer informe.
