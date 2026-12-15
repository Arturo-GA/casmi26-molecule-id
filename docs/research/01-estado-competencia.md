# 01 · Estado de la competencia: complemento a FORUM.md y PUBLIC_PIPELINES.md

El foro está resumido en [`../FORUM.md`](../FORUM.md) y los notebooks públicos en
[`../PUBLIC_PIPELINES.md`](../PUBLIC_PIPELINES.md). Esta página solo añade tres cosas que
allí no están: dónde caen los cortes de medalla, lo que midió paso a paso el autor del
notebook v29, y una réplica independiente que muestra cuánto ruido llevan esas cifras.

Leído en Kaggle el 4-oct-2026. Los números son de sus autores.

## 1. Cortes de medalla en el LB público

2 463 equipos. Con más de mil equipos, Kaggle da oro al top 10 + 0.2 %, plata al top
5 % y bronce al top 10 %.

| Puesto | Score público | Qué marca |
|---|---|---|
| 1 | 0.471 | |
| 2 | 0.466 | |
| 3–5 | 0.441 – 0.435 | |
| 14 | 0.426 | corte de oro |
| 50 | 0.418 | |
| 123 | 0.416 | corte de plata |
| 246 | 0.411 | corte de bronce |
| 400 | 0.406 | |
| 1 627 | 0.230 | nosotros (exp_000) |

Entre el puesto 20 (0.423) y el 400 (0.406) hay 0.017, lo mismo que el error estándar
de la diferencia entre dos envíos en un LB de ~130 moléculas. Cientos de equipos son
forks del mismo notebook, y una parte usa la fuga de `molecule_id` (`../FORUM.md` §7),
que vale ~0.015. El orden dentro de ese pelotón es ruido y la tabla privada (el otro
67 % del test) lo va a barajar.

Lectura nuestra: llegar a la zona de medalla exige igualar la receta pública sin la
fuga (~0.40) y sumarle una ventaja propia de 0.01–0.02 que sea real, es decir, medida
en validación y no en el LB.

## 2. La receta de 0.415 según su propio autor

`PUBLIC_PIPELINES.md` §1 reconstruye el linaje desde el resumen del notebook v44. El
notebook `wangpenghua/casmi26-v29-fusion-pop-glmh` trae su propia tabla, medida envío a
envío, y no coincide del todo:

| Paso | LB público |
|---|---|
| pipeline v4g de Ahmed Berat Özer | 0.366 |
| + prior de popularidad en la lista solo-PubChem | 0.370 |
| + reordenar la lista principal por popularidad | 0.380 |
| base v4i + GLACIER + búsqueda más profunda en PubChem | 0.384 |
| GLACIER solo en espectros `[M+H]+` | 0.390 |
| base v4n + segundo motor + fusión por rangos recíprocos | 0.413 |
| todo junto (v29) | 0.415 |

Aquí el prior de popularidad vale +0.014 en dos pasos; en el resumen de v44, +0.002.
Las dos cifras son compatibles con el ruido.

Lo que ese autor probó y **no** ayudó:

| Cambio | Efecto |
|---|---|
| apagar ICEBERG en la lista principal | −0.013 |
| duplicar el peso de ICEBERG | −0.002 |
| añadir el modelo de huellas `fpnet_full1` | −0.002 |
| un generador de clase 3 mucho más amplio | −0.024 |
| un "router" aprendido que pone primero a los candidatos de PubChem | −0.069 |

Los dos últimos son los únicos efectos grandes de la tabla, y los dos van en la misma
dirección: meter candidatos de fuera del pool por delante de los del pool cuesta caro.

Detalles de la receta que no están en `PUBLIC_PIPELINES.md`:

- Popularidad: `log(1 + nº de sustancias PubChem) + log(1 + nº de artículos PubMed)`,
  con peso 0.25 en la lista solo-PubChem y 0.15 en el top-60 de la lista principal. Los
  200 candidatos más documentados de la ventana de masa entran siempre a la lista corta
  del canal PubChem.
- Los simuladores reordenan solo dentro de cada grupo de la misma fórmula; el grupo
  conserva su bloque de posiciones.
- El autor advierte que su validación con las 250 de `enveda-np-examples` contradijo al
  LB repetidamente: "son moléculas conocidas con muchos espectros públicos, mucho más
  fáciles que el test oculto".

## 3. Una réplica que no reproduce la cifra

Dmitrii Gluzdov (`dmitriigluzdov/casmi-26-from-spectra-to-structures`) copió la
configuración de v29 con arrays de popularidad reconstruidos por él desde los ficheros
oficiales de PubChem y obtuvo **0.393**, no 0.415. Su historial:

| Versión | Cambio | LB público |
|---|---|---|
| 17 | motor v4g + PubChem + ICEBERG | 0.366 |
| 18 | + GLACIER | 0.373 |
| 19 | + búsqueda PubChem más profunda y prior de popularidad | 0.386 |
| 20 | + promoción de candidatos PubChem documentados, pesos de simulador en 1.0 | 0.374 |
| 21 | fusión con el segundo motor solo si `lib_max < 0.9` | 0.401 |
| 22–23 | configuración del v29 público | 0.393 |
| 24 | versión 21 + GLACIER solo en `[M+H]+` | 0.406 |
| 25 | + popularidad también en la lista del segundo motor | 0.395 |
| 26 | peso de popularidad 0.25 en la lista principal | 0.405 |
| 27 | peso 0.25 del simulador al reordenar la lista fusionada | 0.398 |
| 29 | sin prior de popularidad en el canal PubChem | 0.404 |
| 30 | peso 0.3 del segundo motor en la fusión | 0.404 |
| 31 | re-puntuar por fragmentos las moléculas sin score de ICEBERG | 0.410 |
| 32 | modelo de huellas basado en DreaMS en el canal PubChem | 0.405 |

Lo que enseña:

- La misma receta da entre 0.393 y 0.415 según quién la corra. Las variantes de una
  sola perilla (25–30) caen todas a una molécula o molécula y media de la versión 24.
- La versión 20 es el único paso atrás claro, y otra vez es por **promover** candidatos
  de PubChem. En su validación de 250 productos naturales esa regla subía el MRR de
  0.519 a 0.718; en el LB bajó de 0.386 a 0.374. La validación simulaba un producto
  natural bien documentado que falta del pool, una situación que casi no ocurre: 249 de
  las 250 moléculas del panel están en COCONUT.
- El modelo basado en DreaMS no ayudó (versión 32), en línea con el negativo que recoge
  `PUBLIC_PIPELINES.md`.

## 4. Sin novedades del host

A las 21:50 del 4-oct seguían sin respuesta las preguntas sobre el atlas de ICEBERG,
DreaMS, las versiones nuevas de GNPS/MassBank/MoNA, los recursos no comerciales y la
fuga de `molecule_id` (`../FORUM.md` §5 y §7).
