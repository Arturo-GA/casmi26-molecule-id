# CASMI 2026 — revisión del 20–21 de noviembre y señales nuevas

Pedido de Arturo (20-nov): revisar el estado en GitHub y lo avanzado por Codex, los notebooks y
discusiones públicos, y proponer hipótesis que apunten a lugares distintos de los públicos, con énfasis
en columnas de datos poco usadas. Números completos y límites:
[RESULTS.txt](../../experiments/col_signals_20261120/RESULTS.txt).

## Conclusión

Las columnas poco usadas contienen señal real, pero casi nada de ella sobrevive cuando se mide contra
el modelo público fuerte (FPNet) en productos naturales, que es el dominio del test oculto. Lo único
que sí suma ahí es otra cosa: **un segundo modelo espectro→huella de masa exacta, de otra familia
(bins de 0,01 Da), entrenado con todas las bibliotecas**. En ensamble con el FPNet público real añade
+0,04 a +0,05 de MRR@25 en los 250 productos naturales, replicado con dos semillas.

## 1. Dónde está la competencia

- Leaderboard público (20-nov): 0,552 el primero; puestos 2–20 entre 0,540 y 0,508.
- Notebooks públicos: 0,495–0,496. Todos son la misma base con pocas líneas de diferencia.
- El leaderboard público son unas 125 moléculas: pasar una del puesto 2 al 1 vale ~0,004. Entre el
  mejor notebook público y el primero hay unas siete moléculas.
- El test oculto son productos naturales de extractos biológicos en timsTOF. La biblioteca más
  parecida en `train.parquet` es `enveda-np-examples` (250 moléculas). Ahí todos los modelos rinden
  mucho menos: el FPNet público acierta en primer lugar 68 % en moléculas nuevas y 33 % en esas 250.

## 2. Qué usa y qué no usa el stack público

Lectura de código de 17 notebooks (tres informes de revisión; un cuarto quedó incompleto).

| Información | Uso público |
|---|---|
| Masa exacta de fragmentos | El FPNet (modelo principal) la usa con embeddings sinusoidales hasta 0,01 Da. El scorer tardío (kit Sanpier / V80) no: guarda m/z en float16, 0,12–0,24 Da. |
| `collision_energy_ev` | Media y marca de espectro fusionado en FPNet; solo la media en el scorer tardío. |
| `adduct`, `ionization_mode` | Masa neutra y token por espectro. El conjunto de aductos de la molécula se calcula y no se usa. |
| `base_peak_intensity` | No se usa en ningún notebook. |
| Supervivencia del precursor, isótopos | No se usan. |
| Relaciones entre moléculas del test | Red espectral con anclas de train, pública desde el 15-nov. |

## 3. Las hipótesis de Codex

Las rutas generativas (bloques, sitio de enlace, red de transformaciones, dos puertos) cerraron con
2–3 identidades cubiertas de 301 en el panel completo. Las que tocaban columnas (energía, aductos,
detección con BPI) se cerraron en censos de 2 a 12 casos.

Las ideas químicas eran razonables; el método no podía decidir nada. Con muestras tan chicas no se
detecta un efecto real ni se establece un nulo, y casi nunca se entrenó a escala. Además faltó la
comparación correcta: medir contra el FPNet público en productos naturales. Dos de esas rutas
(energía y aductos) sí muestran señal a escala, pero no pasan esa comparación.

## 4. Lo que medí

Banco de prueba propio: 28.001 moléculas de enveda-180 en esqueletos nunca vistos, con espectros
submuestreados como el test visible, más los 250 productos naturales; ~135 candidatas reales por
consulta. Y la prueba decisiva: los puntajes que el FPNet público "fold-safe" publica para las
candidatas de esos 250 productos naturales, que nunca vio.

| Señal | Enveda-180, sobre el scorer tardío público | Productos naturales, sobre el FPNet público real |
|---|---|---|
| Patrón de aductos (verosimilitud) | +0,016 | ≈ 0 (mejor caso +0,013, no significativo) |
| Energía: supervivencia y cambio con CE | +0,034 | sin efecto medible † |
| Intensidad absoluta (BPI) como verosimilitud | +0,014 | sin efecto medible † |
| BPI como entrada del scorer (Kaggle) | 0,000 | **−0,175** † |
| Estructura de energías / contexto como entradas (Kaggle) | −0,015 | −0,02 a −0,04 † |
| Isótopos del precursor | 0 | 0 † |
| Segundo modelo de masa exacta, todas las bibliotecas | +0,067 | **+0,050** (IC95 +0,019 a +0,081) |
| Lo mismo a baja resolución (control) | +0,015 | +0,006 (no significativo) |
| Scorer tardío público (lo que hoy se ensambla) | — | +0,011 (no significativo) |

† Medido en los 250 productos naturales sobre el scorer tardío, no sobre el FPNet. Los productos
naturales de la biblioteca usan otras energías de colisión, así que la señal de energía casi no aplica.

Detalles que importan:

- El modelo de bins solo iguala al FPNet en productos naturales (MRR 0,540 frente a 0,524) con 20
  minutos de entrenamiento. Sin los bins de 0,01 Da cae a 0,294: la masa exacta es el ingrediente.
- La réplica con otra semilla da +0,038 (IC95 +0,007 a +0,069); el promedio de ambas, +0,045.
- El patrón de aductos es química transferible (un modelo entrenado solo con MSnLib predice los
  aductos de los productos naturales de Enveda con AUC 0,87–0,90), pero el FPNet ya distingue esos
  grupos funcionales entre sus primeras candidatas.

## 5. Caminos, en orden

1. **Segundo modelo de masa exacta por bins, entrenado con todas las bibliotecas.** Integrarlo como
   puntaje tardío junto al FPNet, en el lugar que hoy ocupa el scorer de baja resolución. No meterlo
   dentro de los rankers ya calibrados: las ablaciones públicas muestran que eso pierde.
2. **Usar el FPNet fold-safe y su panel como puerta de validación.** Permite medir cualquier señal
   contra el modelo real, en productos naturales, en minutos y sin GPU.
3. **Patrón de aductos y energía**: guardarlos como desempate de peso bajo; no invertir más.
4. **No seguir:** BPI, isótopos, entradas nuevas al scorer público, rutas generativas tal como estaban.

## 6. Siguiente paso concreto

- Versión de producción del modelo de bins: más bits de huella (los 10.226 del FPNet), varias
  semillas, entrenamiento con todos los datos.
- Validación honesta en los cinco folds con los FPNet fold-safe, además del panel.
- Integración en la base pública 0,495 y comparación de listas contra la base sin cambios.
- Un envío. Con 125 moléculas el leaderboard no puede confirmar +0,01; la decisión se apoya en el
  panel de productos naturales.

## 7. Kaggle

Dos notebooks privados GPU (`jarturo/casmi26-k1-column-signals-s1` y `-s2`). La semilla 2 terminó en
65 minutos y es la que figura en la tabla; la semilla 1 quedó en cola. Protocolo:
[PROTOCOL.txt](../../experiments/col_signals_20261120/kaggle_k1/PROTOCOL.txt).

## Límites

- Nada se envió; todo es validación propia. Las candidatas siempre incluyen la respuesta.
- La prueba contra el FPNet usa 207 moléculas y solo las candidatas del pool público con identidad
  publicada (media 23,5), no la lista completa de PubChem.
- El FPNet fold-0 es uno de cinco, y la tubería pública tiene además otros motores y priors: el
  efecto dentro de la tubería completa será menor y no está medido.
- La transferencia de 250 productos naturales de biblioteca al test oculto es una suposición.
