# Ideas pendientes, en orden de rendimiento esperado por hora de trabajo

> Revisión del 4-oct-2026: estas ideas, con la evidencia nueva a favor y en contra de cada
> una y un criterio para aceptarlas, están en [BACKLOG.md](BACKLOG.md). Tres cambios de
> fondo: la huella de consenso suave está medida peor que el máximo sobre análogos; la
> fórmula no sirve como filtro de candidatos (reduce 1.4×); y el canal espectro → huella
> ya no es lo único que separa al linaje público, que ahora usa modelos molécula →
> espectro.

Todo lo de aquí es CPU salvo donde se indique.

## Ya implementado (v1)

- Ventana de masa neutra ±10 ppm sobre pool train + COCONUT.
- Similitud de entropía espectral con ponderación de baja entropía.
- Búsqueda con desplazamiento de masa ±200 Da → 80 análogos.
- Propagación `sim^3 · Tanimoto` con huellas Morgan (radio 2, 2048 bits).
- Fusión de los espectros de una misma molécula antes de buscar.
- Anclaje de hits directos con similitud ≥ 0.60.

## Siguiente (alto valor, bajo costo)

1. **Validación propia.** Simular Clase 1 y Clase 2 quitando de la librería todos los
   espectros de N estructuras y midiendo MRR@25 sobre ellas. Sin esto, cada cambio es
   a ciegas; es lo primero que hay que construir.
2. **Similitud coseno modificada de verdad.** Hoy se toma `max(directa, desplazada)`.
   La versión correcta permite que *cada pico* se empareje directo o desplazado en un
   solo pase (asignación greedy). Debería mejorar la calidad de los análogos.
3. **Canal de pérdidas neutras.** Comparar `precursor − m/z` en vez de `m/z`: captura
   las pérdidas comunes (H₂O, CO, azúcares) y es casi ortogonal al canal de fragmentos.
   Reportado como una de las mejoras que llevó 0.193 → 0.205.
4. **Ponderar el aducto.** Un análogo medido con el mismo aducto y energía de colisión
   parecida es más informativo; hoy todos pesan igual.
5. **Buscar por espectro y agregar, en vez de fusionar.** Fusionar es rápido (400
   consultas en vez de 1 500) pero mezcla aductos distintos. Comparar ambas.
6. **Calibrar `DIRECT_HI` y `SIM_POWER`** contra la validación propia, no a ojo.

## Mediano plazo

7. **Fragmentación in-silico (MetFrag-lite).** Romper 1–2 enlaces del candidato y
   medir qué fracción de la intensidad observada se explica. Evidencia independiente
   de la librería; es lo que llevó a otros de 0.245 a 0.266. Costoso en CPU pero
   aplicable solo a los ~25 finalistas por molécula.
8. **Ranker aprendido.** Con la validación propia construida, entrenar un GBDT sobre
   features (similitud directa, similitud de análogo, Tanimoto, error de masa,
   número de candidatos, explicabilidad de picos) en vez de combinar a mano.
9. **Fórmula molecular primero.** Derivar la fórmula del precursor y filtrar el pool
   por fórmula exacta en vez de por masa: elimina candidatos con la misma masa
   nominal pero fórmula imposible.
10. **Priorizar por clase de espectro.** `enveda-np-examples` y `enveda-180` son del
    mismo instrumento que el test; sus similitudes son más fiables que las de GNPS.

## Descartado / probado por otros con resultado negativo

- **Añadir PubChem completo al pool**: −0.35 de MRR por dilución.
- **ChEBI + LIPID MAPS**: subía en validación, bajaba en LB (0.299 → 0.295).
- **Prior de NP-likeness como criterio de orden**: 0.037 de MRR, peor que el azar
  informado por masa.
- **Generación autoregresiva de SMILES**: el tutorial oficial la usa, pero no compite
  con recuperación bajo esta métrica.

## Requiere GPU (fuera del alcance actual)

- Modelo espectro → huella molecular y ranking por `f · z`. Es el canal que lleva a
  los mejores públicos de 0.266 a 0.299. Si se quisiera, el entrenamiento se puede
  hacer en una sesión GPU aparte y el modelo entrenado se adjunta como dataset: la
  *inferencia* del envío seguiría siendo CPU.
