# Ronda 32 — Una auditoría externa que confirma nuestros cierres y acota lo que queda

Fecha: 2026-12-12. Fuente principal: *Auditing two-stage MS/MS molecular retrieval on
MassSpecGym v1.5: Reranking gains, candidate priors and spectrum dependence*
([arXiv 2611.28096](https://arxiv.org/html/2611.28096)). Es una auditoría independiente del
mismo problema que el nuestro, en MassSpecGym v1.5, con 17 556 espectros de test oficial.

## 1. Lo que confirma, y que ya habíamos medido

**La discriminación estructural aprendida a partir de fragmentos no está establecida.** Es su
conclusión textual: *learned peak–fragment similarity did not improve on the constant coverage
score*. Y su tabla de características incluye, entre otras, **cobertura de intensidad exclusiva**
y **fracción de picos exclusivos**, que es exactamente la idea de mi Z-3 de la ronda 28. La
probaron dentro de un reordenador entrenado y no aportó sobre la cobertura constante.

Así que la línea de fragmentos queda cerrada por tres vías independientes: la medición de
experimentos de hoy (7 de 10 empates exactos), mi propia medición estructural (la diferencia
existe pero no se observa), y una auditoría externa que lo probó con un modelo entrenado y no
sacó nada. No es una limitación de nuestra implementación.

**La viabilidad de masa sí aporta.** Sus características de *mass feasibility* suben el R@1 del
test **2.52 puntos** sobre un árbol que ya tenía el puntaje de cobertura. Coincide con lo que
R36 midió aquí con `mass_distance` y con el peso del `mass_lead` del stack.

**El reordenador no puede rescatar lo que no está en la lista corta.** Lo dicen igual que mi
ronda 27: 21 de nuestras 43 consultas de panel tienen la verdad fuera de las 25.

## 2. Lo que añade y nos debería preocupar

**El prior de candidatas hace casi la mitad del trabajo.** Mediciones suyas:

| Variante | R@1 |
|---|---|
| Sistema final (etapa 1 + reordenador) | 31.05 % |
| Solo etapa 1 | ~21.0 % |
| **Sin espectro, solo candidatas** | **7.87 %** |
| Con el espectro reemplazado por un espectro medio de entrenamiento | **13.75 %** |

Es decir: casi 14 de los 31 puntos se consiguen **sin el espectro real de la consulta**. Eso es
el prior de popularidad y de catálogo. Coincide exactamente con lo que midió el otro hilo sobre
la celda de Codex: "casi todo el efecto fue popularidad".

**Consecuencia directa para la segunda final**: si B se diferencia de A por un mecanismo que se
apoya en priors, no se está diferenciando en nada; A ya los tiene. B tiene que diferenciarse en
algo que dependa del espectro.

**Dependencia del vecino de entrenamiento, cuantificada.** Al quitar los vecinos cercanos de
entrenamiento de 200 moléculas de validación bien cubiertas, el R@20 de la etapa 1 **cae de
91.0 % a 62.0 %**, frente a un control de tamaño igual quitando moléculas al azar. Eso es, en
números ajenos, por qué la clase 3 es tan dura: la recuperación se desploma sin vecinos
cercanos en el entrenamiento. Y respalda que las 21 ausentes de nuestro panel son un problema
de generación, no de orden.

**Los errores de primer puesto se agrupan por molécula**, con una correlación intraclase de
**0.74** en la etapa 1. Esto es metodológico y nos toca: cualquier intervalo de confianza
calculado **por espectro** y no por molécula está sobreestimando la precisión. Nuestros paneles
son por molécula, así que vamos bien, pero conviene que el bootstrap de experimentos agrupe por
molécula de forma explícita y que lo diga en el informe.

**El reordenamiento aumenta la dependencia del espectro.** Al reemplazar el espectro de la
consulta por el de otra molécula con el mismo aducto y masa de precursor, el R@1 baja 9.0 puntos
(15.3 con moléculas pesadas por igual). Es el mismo control de intercambio que usamos en R34 y
R35, y da en la misma dirección.

## 3. Lo único accionable que saco

No propongo adoptar nada de este trabajo: es MassSpecGym, química general, y nuestro stack ya
tiene viabilidad de masa y priors. Saco dos cosas:

1. **Una advertencia para elegir B**: cualquier variante cuyo efecto venga de priors es
   indistinguible de A. Las dos ideas que quedan abiertas de la ronda 31 (cobertura ciega a
   ICE/GL por presupuesto, y cobertura de modo negativo) sí dependen del espectro, y por eso son
   mejores candidatas para B que todo lo que propuse en las rondas 24 a 28.
2. **Una precisión de método**: pedir que los intervalos se calculen agrupando por molécula, no
   por espectro, dada la correlación intraclase de 0.74 que ellos miden.

## 4. Lo que no sé

- No leí el artículo completo: la página son ~120 000 caracteres y la recuperé en dos trozos; el
  segundo cayó en una tabla de definiciones de métricas y no llegué a sus conclusiones ni a sus
  limitaciones propias.
- Sus números son de MassSpecGym v1.5, no de nuestro test de productos naturales en timsTOF. La
  dirección de los hallazgos es lo que importa, no las cifras.
- No comprobé si su código o sus pesos están publicados; si lo estuvieran, seguirían siendo
  inservibles dentro de Kaggle por lo de la ronda 31.

Fuentes:
- [Auditing two-stage MS/MS molecular retrieval on MassSpecGym v1.5, arXiv 2611.28096](https://arxiv.org/html/2611.28096)
- [MassSpecGym in the Wild: Uncovering and Correcting Evaluation Pitfalls, arXiv 2606.19624](https://arxiv.org/html/2606.19624)
