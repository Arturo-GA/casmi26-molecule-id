# Ronda 65 — Cómo se construye el consenso de espectros (y una hipótesis mía, cerrada por la fuente)

Fecha: 2026-12-12. **Dato** = verificado con fuente; **inferencia** = mía.

## Mi hipótesis de entrada, y su refutación en el mismo sitio

Iba a proponer lo siguiente: en vez de fundir los ~3.7 espectros por molécula en uno,
**puntuar cada espectro por separado y agregar los rangos** (al estilo de la fusión Z-RRF que
ya usamos entre canales, pero entre energías). El motivo era bueno: el repo de
`christianmcb` midió que la mediana del coseno entre 20 y 60 eV es **0.33**, así que los
espectros de energías distintas se parecen poco y promediarlos podría diluir.

**Dato que lo cierra, de la propia literatura:** *Learning from All Views: A Multiview
Contrastive Framework for Metabolite Annotation* (Anal. Chem. 2026, PMC12980492) reporta
explícitamente que **agregar-y-luego-ordenar vence a ordenar-y-luego-agregar**. Mi propuesta
era la segunda. **No la presento.** Queda escrita como descartada por evidencia externa, sin
gastar cómputo.

## Lo que sí dice el artículo, y que es un dato fuerte

- Sus cuatro "vistas" son grafo molecular, huella molecular, **espectro individual** y
  **espectro de consenso**, este último construido *"aggregating measurements across collision
  energies"*.
- Entrenado y evaluado en **MassSpecGym** (conjunto completo y subconjunto `[M+H]+`). **NIST no
  es dato de entrenamiento ni de evaluación**: aparece solo como ejemplo en la introducción y
  como fuente de candidatos (NIST23) en un caso de estudio.
- Recuperación rank@1 con candidatos **por masa**: MVP mol-cs **36.0 %**, MVP mol-s 26.4 %,
  JESTR 15.1 %, JESTR-NR 15.6 %, MIST 14.6 %, ESP 10.7 %.
- Con candidatos **por fórmula**: MVP mol-cs 14.0 %, mol-s 11.1 %, JESTR 11.9 %, MIST 9.6 %,
  ESP 11.1 %.
- **El consenso vale ~10 puntos**: 36.0 % con espectro de consenso frente a 26.4 % con un solo
  espectro, con candidatos por masa (y ~3 puntos por fórmula).
- Pesos y código en `github.com/HassounLab/MVP`, con interfaz en Hugging Face. **No declara
  licencia** del software; el CC-BY cubre el artículo.

**Inferencia.** Dos lecturas, y la segunda es la útil para nosotros. La primera: MVP es otro
modelo entrenado en MassSpecGym con pesos públicos, del **mismo laboratorio que MS-AGG**, que
ya está en el encargo de fusión aprendida; pero sin licencia declarada y a dos días del cierre,
no lo propongo como dependencia. La segunda, que es la que importa: si pasar de un espectro al
consenso vale diez puntos en su montaje, entonces **cómo construimos nuestro consenso es una
palanca medible**, y nunca la hemos tratado como tal.

## Propuesta P65: auditar y variar la construcción del consenso

Lo que sabemos de nuestro propio código: `balanced_spectra` toma los **120 picos** más
intensos con un máximo de **12 grupos**, y en R37 se promediaron **todos** los espectros con la
energía desconocida conservada como desconocida. No sabemos si esa es la mejor fusión, porque
nunca se comparó con otra.

1. **Auditoría (lectura, minutos).** Dejar escrito, en una línea por canal, cómo entra el
   multiespectro: promedio, concatenación, selección de un espectro, o por energía.
2. **Tres variantes, mismas listas, mismos canales, sin pesos nuevos:**
   - (a) actual, como control;
   - (b) media de intensidades con **raíz cuadrada** antes de promediar (la transformación que
     usa el propio MS2DeepScore y que atenúa los picos dominantes de una sola energía);
   - (c) **máximo por contenedor** de m/z en vez de media (conserva el pico que solo aparece en
     una energía, que es justo la información que el promedio diluye).
3. Elegir entre las tres **en una mitad estratificada** y leer una vez en la otra.
4. **Criterio:** ΔMRR con IC95 > 0 en la mitad no usada, contra la pareja que se entrega.
5. **Costo:** no hay descargas ni pesos ni GPU; es recomputar los canales baratos con otro
   preprocesado. Cronometrar antes, como en G58a.

**Riesgo declarado:** cambiar el preprocesado toca **todas** las listas, incluidas las que hoy
funcionan, así que el control sobre las cubiertas no es opcional. Es el mismo riesgo que
mostró exp57, donde una métrica subió mientras el orden de isómeros bajaba.

## Fuentes

- *Learning from All Views: A Multiview Contrastive Framework for Metabolite Annotation*,
  Anal. Chem. 2026, https://pmc.ncbi.nlm.nih.gov/articles/PMC12980492/ (código y pesos:
  `github.com/HassounLab/MVP`, sin licencia declarada).
- Mediana de coseno 20 vs 60 eV = 0.33: repo `christianmcb/enveda-casmi26` (ronda anterior).
