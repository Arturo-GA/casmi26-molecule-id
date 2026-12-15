# Ronda 44 — Propagación dentro del test: la cabeza que no sale del scorer

Fecha: 2026-12-12 (hora de Perú). Hilo: "Averiguar cómo es el test oculto".
Es la vía concreta que sale de la pista de la ronda 42 (los puestos 206 y 222 deciden la cabeza con
otra cosa), y es la única que se puede construir **sin datos externos**.

## La idea

**[dato oficial, pestaña Data]** *"Para imitar una mezcla compleja real, la distribución entre
clases — y qué molécula pertenece a cuál — permanece oculta."* Y la descripción de la competencia
habla de moléculas detectadas **en extractos biológicos complejos**.

**[inferencia]** ~400 moléculas que salen de un número **limitado** de extractos no son 400 sorteos
independientes de todo el espacio químico: son familias. En un extracto de planta aparecen a la vez
la aglicona y sus glicósidos, el ácido y su éster, el compuesto y su homólogo con un metilo más.

Eso significa que **el conjunto de test se informa a sí mismo**: acertar una molécula es evidencia
sobre sus vecinas. Y es una fuente de decisión de cabeza **completamente distinta del scorer**, que
es justo lo que las rondas 40, 41 y 42 dicen que hace falta para el segundo final.

**Ventaja decisiva frente a todo lo demás que he propuesto hoy:** no necesita descargar nada, no
tiene problema de elegibilidad, no usa internet (que está prohibido en el kernel) y el
`test.parquet` está disponible dentro del propio notebook.

## Lo que se puede calcular sin ninguna etiqueta

Solo con los **precursores y los aductos** del test, antes de saber ninguna estructura:

1. **Pares de moléculas del test cuya masa neutra difiere exactamente en una pérdida conocida**, a
   10 ppm: 162,0528 (hexosa), 146,0579 (desoxihexosa), 132,0423 (pentosa), 176,0321 (glucurónido),
   79,9568 (sulfato), 42,0106 (acetilo), 14,0157 (metilo), 2,0157 (dos hidrógenos),
   15,9949 (oxígeno). Las cinco primeras ya están calculadas y verificadas en las rondas 33 y 35.
2. **Grupos conectados** por esas diferencias. Cada grupo es una familia candidata.
3. **Similitud espectral directa entre dos moléculas del test**, que no necesita candidatas: dos
   espectros con muchos fragmentos comunes son parientes, aunque no sepamos de qué.

## Cómo se convierte en una decisión de cabeza

Para un par (A, B) del test unido por, digamos, una hexosa, y con A ya identificado con confianza
alta por el pipeline:

- **Las candidatas de B que sean "A más una hexosa" suben.** Y al revés: si B es el grande y A el
  pequeño, las candidatas de A que sean la aglicona de la mejor candidata de B suben.
- Eso **mueve el puesto 1**, que es donde está toda la ganancia (ronda 40), y lo mueve por una razón
  que el scorer no conoce.

Es, literalmente, la *"in-test structure propagation"* que declara el puesto 222.

## El diagnóstico que decide si existe la señal (barato, hoy, sin etiquetas)

1. Sobre el **`test.parquet` visible** (son ejemplos de train, pero sirven para medir el mecanismo):
   contar **cuántos pares** de moléculas distintas están unidos por una de esas diferencias a 10 ppm,
   y cuántas moléculas quedan en algún grupo de tamaño ≥ 2.
2. **Control imprescindible**: repetir el conteo sobre un conjunto de moléculas **sacadas al azar de
   train** del mismo tamaño y con una distribución de masas parecida. Si el test visible no tiene más
   pares que el azar, **la hipótesis de las familias es falsa** y hay que tirarla.
3. Si hay señal, verificar con las **etiquetas conocidas del test visible** cuántos de esos pares son
   de verdad una pareja aglicona/glicósido (o lo que toque), y no una coincidencia de masa.

El punto 2 es el que convierte esto en ciencia y no en una corazonada. **Las coincidencias de masa a
10 ppm existen por azar**, y la pregunta entera es si hay **más** de las que debería.

## Si la señal existe, cómo usarla sin riesgo

- Aplicarla **solo** cuando el pipeline no tiene un acierto de biblioteca fuerte (la puerta `LIB_TAU`
  ya existe), para no estropear las cabezas que ya funcionan.
- Y medir en el panel, no en el leaderboard.

## Lo que esto NO dice

- **Que las familias existan en el test es una inferencia**, apoyada solo en que el anfitrión dice
  "mezcla compleja real" y "extractos biológicos". El punto 2 del diagnóstico existe para refutarla.
- **El test visible son ejemplos de train**, así que un recuento alto ahí **no demuestra** que el test
  oculto tenga familias: demuestra que el mecanismo se puede calcular. La única prueba de que hay
  familias en el oculto llegaría del propio re-run, y para entonces ya está enviado.
- No he medido nada: no tengo `test.parquet` en este contenedor.
- Las diferencias de masa pequeñas (2,0157, 14,0157) tendrán **muchísimas** coincidencias por azar:
  el control del punto 2 hay que hacerlo **por cada diferencia**, no agregado.
- No sé si el pipeline ya hace algo parecido. **Preguntar antes de implementar.**
- No se tocó ningún archivo del repositorio ni ninguna submission.
