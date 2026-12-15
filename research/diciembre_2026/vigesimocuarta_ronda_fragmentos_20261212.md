# CASMI 2026, ronda 24: cómo reforzar el puntaje por fragmentos explicados entre isómeros de igual fórmula (12-dic-2026, ~17:50 UTC)

Punto de partida: la prueba de Codex reordena solo entre candidatas de la misma fórmula contando los picos observados compatibles con cada estructura. Frente a A cambia 50 primeros puestos, gana 20 y pierde 2, y da +0,0036 en las 357 limpias. Es la primera señal que mueve el primer puesto sin romper aciertos, así que esta ronda busca con qué reforzarla, en CPU y sin NIST.

## 1. Lo más importante: contar picos es la versión más débil del puntaje (dato)

MetFrag publicó la forma exacta de su puntaje y **no cuenta picos**. Cada pico explicado aporta:

```
(masa_relativa ^ 1,84) · (intensidad_relativa ^ 0,59) / (suma de energías de disociación de los enlaces rotos ^ 0,47)
```

con profundidad de árbol 2, es decir hasta dos cortes, que es lo que permite abrir anillos. Cuando un pico encaja con varios fragmentos se toma el de menor denominador.

**Efecto medido de pasar de la versión antigua a esa:** en 473 espectros de Orbitrap con candidatas de ChemSpider, los primeros puestos pasaron de 73 (15 %) a **105 (22 %)**, y el rango mediano de 8 a 4. En otro conjunto de 102 compuestos, la mediana pasó de 18,5 a 14,5.

Fuente: [Ruttkies 2016, MetFrag relaunched](https://www.dora.lib4ri.ch/eawag/dload/eawag:10393/PDF/Ruttkies-2016-MetFrag_relaunched-(published_version).pdf).

**Inferencia.** Los tres ingredientes que le faltan al conteo son exactamente los que discriminan isómeros de posición:
- **El exponente 1,84 sobre la masa relativa.** Un fragmento grande explicado vale mucho más que uno pequeño, y los fragmentos que distinguen dónde está un sustituyente son los grandes. Contar picos trata igual a un fragmento de 70 Da que a uno de 380 Da.
- **El exponente 0,59 sobre la intensidad.** Un pico intenso explicado pesa más, con rendimiento decreciente.
- **El denominador de energía de disociación.** Penaliza explicar un pico rompiendo enlaces que no se rompen. Sin eso, una estructura "explica" casi cualquier pico si se le permiten cortes arbitrarios, y por eso el conteo satura entre isómeros.

**Costo:** nulo en datos y bajo en código. Las masas relativas y las intensidades ya están; la tabla de energías de disociación por tipo de enlace es un diccionario pequeño. MetFrag completo tardaba 54 s por consulta en un hilo contra listas enteras de candidatas; nuestro caso es solo las candidatas de igual fórmula que ya están entre las 25, así que es una fracción de eso.

## 2. Añadir el término de pérdidas neutras, no solo de picos (dato)

El trabajo de aprendizaje estadístico de anotaciones de MetFrag puntúa **dos cosas**: la probabilidad de la huella de un fragmento dado el pico, y la misma para la **pérdida neutra**. Con eso los primeros puestos en CASMI 2016 pasaron de 5 a 21 sobre 87 espectros, y superó a CSI:IOKR (21 contra 16 en primer puesto, 55 contra 46 en top-10).

Se entrenó con 5.622 espectros de MoNA y GNPS más los de entrenamiento de CASMI, **sin NIST**, y el código es abierto: `ipb-halle/MetFragRelaunched`, rama `feature/statistical_scoring`, con las opciones `AutomatedPeakFingerprintAnnotationScore` y `AutomatedLossFingerprintAnnotationScore`.

**Inferencia.** El modelo es simple: cuentas con prior de Dirichlet sobre pares (bin de m/z, bit de huella circular), usando los 40 picos más intensos. Nosotros tenemos 2,5 millones de espectros de train sin NIST, que es 400 veces más datos de los que ellos usaron. Es entrenable con un contador, sin GPU. **Pero integrarlo al notebook de 9 h a dos días del cierre es el riesgo, no el entrenamiento.**

## 3. Una regla química concreta para nuestra química dominante (dato, con límites)

Sobre flavonas preniladas de *Artocarpus*, en modo negativo, se reporta que:
- Un **prenilo en C-8 da una pérdida de C5H10 por efecto orto** (70,078 Da), y un prenilo en C-6 **no la da**. Los autores usan justamente eso para separar las dos posiciones.
- Un **geranilo en C-8 da pérdida de C6H12** (84,094 Da), más marcada si hay un metoxilo.
- Un prenilo en C-3 que cicla a pirano con el 2'-OH del anillo B cambia el patrón de ruptura del anillo C, de 1,4A⁻/1,4B⁻ a retro-Diels-Alder.

Fuente: [PMC6943520](https://pmc.ncbi.nlm.nih.gov/articles/PMC6943520/).

**Por qué nos toca de lleno:** los 17 fallos de cobertura de Rypar son flavanonas preniladas de *Paulownia*, y la diferencia entre varias de ellas es exactamente dónde está el prenilo. El test incluye `[M-H]-` entre sus diez aductos, así que la vista negativa existe.

**Límites que hay que decir:** son 15 compuestos de un solo género, en modo negativo, y el trabajo no lo valida como regla automática. Es una hipótesis con respaldo publicado, no un hecho transferible.

## Propuestas medibles, por costo

| Id | Qué | Criterio de éxito | Costo |
|---|---|---|---|
| **Y-1** | Reemplazar el conteo de picos por la fórmula de MetFrag: masa_rel^1,84 · int_rel^0,59, con profundidad 2 | más primeros puestos ganados que perdidos en las 357, y ΔMRR > el +0,0036 actual | muy bajo, es aritmética sobre lo ya calculado |
| **Y-2** | Añadir el denominador de energía de disociación, exponente 0,47 | igual | bajo, un diccionario de energías por tipo de enlace |
| **Y-3** | Añadir el término de pérdidas neutras: puntuar también el complemento precursor−pico | igual | bajo, los mismos datos |
| **Y-4** | Regla del efecto orto: si hay vista `[M-H]-`, premiar las candidatas con prenilo en C-8 cuando se observa la pérdida de C5H10, y castigarlas cuando no | informar aparte solo las consultas con prenilo y vista negativa | medio, requiere detectar el patrón con SMARTS |
| **Y-5** | Anotación estadística entrenada con train.parquet, al estilo de `AutomatedPeakFingerprintAnnotationScore` | igual | alto para dos días; lo dejaría fuera salvo que Y-1 a Y-3 salgan muy bien y sobre tiempo |

**Orden recomendado: Y-1, luego Y-3, luego Y-2.** Y-1 y Y-3 no necesitan ningún dato nuevo y la evidencia publicada de su efecto es la más fuerte de la lista. Y-4 solo si Y-1 a Y-3 dejan tiempo, y midiéndola aparte porque su respaldo es el más estrecho.

**Nota de contexto de la ronda 23:** esta señal es doblemente valiosa ahora, porque mueve 50 primeros puestos. Según el cálculo de la ronda 22, una B que difiera en 50 consultas aporta 0,005 por el máximo de los dos finales, además de su propia ganancia de +0,0036. Es la única palanca que gana y diverge a la vez.
