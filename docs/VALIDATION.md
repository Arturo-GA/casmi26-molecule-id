# Protocolo de validación (4-oct-2026)

Cómo medir un cambio sin engañarse. Todo lo de aquí sale de errores que otros ya
cometieron y documentaron (`FORUM.md` §3, `PUBLIC_PIPELINES.md` §2). `IDEAS.md` ya decía
que la validación propia es lo primero; esto es el detalle de cómo construirla.

## 1. Identidad y splits

- Una sola clave en todo el código: SMILES sin estereoquímica → tautómero canónico
  (RDKit 2026.03.3) → primeros 14 caracteres del InChIKey. Es la de la métrica. El
  `inchikey14` de `train.parquet` es, según la página de datos, el primer bloque del
  InChIKey de la estructura; la clave de la métrica se calcula después de canonicalizar
  tautómeros y puede diferir (ejemplo en el hilo 744556 del foro).
- Todo split es por estructura (esa clave), nunca por espectro ni por librería.
- Tres conjuntos de estructuras disjuntos:
  1. **Entrenamiento** de modelos.
  2. **Selección** de checkpoint e hiperparámetros de los modelos. De una familia distinta
     de la evaluación: por ejemplo, estructuras cuyo mejor espectro es de Orbitrap para
     seleccionar y timsTOF para evaluar, o librerías distintas.
  3. **Evaluación**: los paneles de la sección 2. Nunca se usan para elegir checkpoint.
- Cualquier modelo ajeno (FPNet público, `fpnet_full1`) vio estructuras que no
  controlamos. `fpnet_full1` vio todo train incluido `enveda-np-examples`: con él no se
  puede validar sobre estructuras de train. Usarlo solo para envíos, o validar con un
  modelo equivalente entrenado sin las estructuras de evaluación.

## 2. Paneles

Cada panel es un conjunto de estructuras con sus espectros de consulta. Tamaño: 250 o más
(el error estándar del MRR con 250 moléculas es ~0.03; las diferencias entre dos sistemas
sobre las mismas moléculas se miden pareadas y tienen menos ruido).

**C1: clase 1 simulada.** La consulta usa los espectros de una librería de origen; de la
librería de referencia se retira esa librería entera (no solo la estructura). Si no, se
recupera el mismo espectro y da 1.000. Referencia ajena: 0.87–0.93.

**C2: clase 2 simulada, pool de nivel 0.** Se retiran de la librería de referencia todos
los espectros de la estructura en todas las librerías. La estructura sigue en el pool.
Referencia ajena: 0.52 solo con análogos; 0.61–0.63 con cuatro canales.

**C2x: clase 2 fuera del nivel 0.** Igual que C2, pero además se retira la estructura del
pool de nivel 0 y solo es alcanzable por el nivel de PubChem. Mide el canal de PubChem y
el calibrador de niveles.

**C3: clase 3 simulada.** La estructura se retira de todos los pools. Solo sirve para
medir retención de un generador ("¿la estructura correcta entra en la lista?"). Su
resultado sobreestima unas 3× lo real: descontarlo.

**ISO: panel de isómeros.** Para cada estructura, ella más sus rivales de la misma
fórmula. Dos variantes: todos los isómeros del pool, y los mejor puntuados por la primera
etapa (unas pocas docenas). Es el panel para desarrollar el especialista en isómeros.

**Variantes por origen de la consulta.** Al menos:

- `enveda-np-examples` (timsTOF + productos naturales): el más parecido al test, solo 250
  estructuras. Solo evaluación, nunca selección ni ajuste.
- gnps, riken, mona + msdial, massbank: cuatro paneles independientes de librerías
  públicas.
- enveda-180 (timsTOF, química de fármacos): mide el efecto de instrumento sin el de
  química.

Un cambio se acepta si se sostiene en `enveda-np-examples` y en la mayoría de los otros.

## 3. Fugas que hay que cerrar

| Fuga | Síntoma | Cierre |
|---|---|---|
| La consulta queda en la librería | C1 da ~1.000 | retirar la librería de origen |
| La estructura sigue con espectros en otra librería | C2 da 0.33–0.37 solo con búsqueda de librería | retirar por clave en todas |
| Features de procedencia (`src`, NP-likeness con NaN, pertenencia a bases curadas, popularidad) | C2 salta a ~0.9 | no dárselas al ranker; si se usa popularidad, medirla aparte |
| El modelo de huella vio la estructura | el canal del modelo rinde mucho más en validación que en el leaderboard | modelos entrenados sin las estructuras de evaluación |
| Checkpoint elegido sobre la distribución de evaluación | validación +0.027, leaderboard −0.024 | conjunto de selección de otra familia |
| Hiperparámetros ajustados en el panel que se reporta | +0.065 que fuera de muestra es +0.023 | ajustar en un panel, reportar en los demás |
| Features relativas al conjunto con conjuntos distintos en train e inferencia | caída no explicada al cambiar el tope o la ventana | misma construcción del conjunto en ambos lados |
| Fuente de candidatos filtrada por las masas del test visible | el envío devuelve exactamente el puntaje base | construir dentro de la corrida |

Prueba de humo para cualquier modelo que mire estructuras: enmascarar el espectro y
comprobar que cae a nivel de azar. Si no cae, está explotando un atajo (formato de SMILES,
orden de la base, popularidad).

## 4. Ruido y decisión

- Fijar todas las semillas. `HistGradientBoostingClassifier` usa `random_state=None` por
  defecto: el mismo notebook dio 0.292 y 0.298.
- Reportar la media de al menos 4 semillas del ranker. Dispersión ajena entre conjuntos de
  4 semillas: 0.006.
- Comparar sistemas de forma pareada sobre las mismas moléculas, con intervalo por
  bootstrap sobre moléculas.
- Preferir curvas a puntos: un parámetro barrido en 5–7 valores con forma suave es
  evidencia aunque cada punto esté dentro del ruido.
- Umbral propuesto para gastar un envío (regla nuestra, ajustable): mejora ≥ 0.01 en el
  LB predicho, sostenida en `enveda-np-examples` y en al menos dos paneles más.
- Lo que el leaderboard puede distinguir: con ~130 moléculas públicas, el error estándar
  de la diferencia entre dos envíos es ~0.016. Una mejora real de menos de ~0.03 puede no
  verse. No encadenar decisiones sobre diferencias de 0.005.
- El privado usa el otro 67 % (~270 moléculas): menos ruido, y composición de clases que
  puede diferir de la pública.

## 5. Del panel al leaderboard

LB predicho con las constantes ajenas (reajustar cuando haya envíos propios):

```
LB_pred = A · MRR(C1) + B · MRR(C2)        A ≈ 0.162, B ≈ 0.22–0.27
```

- B no es constante: en el linaje público subió de 0.20 a 0.27 a medida que mejoraba el
  ranker, porque su C2 es más difícil que la clase 2 real. Reajustar A y B tras cada envío
  propio.
- Una mejora en el panel ISO se multiplica por la fracción de moléculas que se deciden
  entre isómeros (~un tercio) y se descuenta por solapamiento con el resto del pipeline.
- Guardar por cada envío: LB predicho, LB real y su cociente. Un canal cuyo optimismo
  crece (4 % → 20 % en el caso documentado) está sobreajustado a la validación.

## 6. Sondas de leaderboard que valen un envío

Envíos de medición, con candidatos reales (nunca relleno):

- Solo librería: da A·c₁ con nuestro motor. Referencia ajena: 0.151–0.158.
- Mismo notebook dos veces sin cambios: mide el ruido real del envío.
- Lista completa frente a lista sin los puestos 2–25: cuánto del puntaje es primer puesto.
- Con y sin nivel de PubChem: la única forma de medir recall fuera del pool, porque
  ningún panel local lo mide bien.

## 7. Diagnósticos por corrida

Además de los de `EXPERIMENTS.md`:

- Retención por clase simulada después de cada poda (ventana, topes, deduplicación).
- Distribución del rango de la respuesta: puesto 1, 2, 3, 4–25, > 25, ausente.
- Fracción de errores con ganador de la misma fórmula.
- Tanimoto entre ganador y respuesta en los errores.
- Fracción de la lista final que viene de cada nivel del pool y su tasa de acierto.
- Calibración del ranker: probabilidad predicha del primero frente a acierto observado,
  por deciles.
