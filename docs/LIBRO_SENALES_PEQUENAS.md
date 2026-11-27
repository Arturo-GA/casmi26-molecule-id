# Libro de señales pequeñas

Regla de Arturo: guardar y apilar las mejoras pequeñas que tienen evidencia a favor, porque pueden ser el diferencial para la medalla. Aquí queda cada señal con su evidencia, su estado y la condición para apilarla. Se actualiza en cada lectura nueva. Abierto el 26-nov-2026; plan vigente en [SIGUIENTES_EXPERIMENTOS_20261125.md](SIGUIENTES_EXPERIMENTOS_20261125.md).

## Señales vivas

| Señal | Qué es | Evidencia | Tablero | Estado y destino |
|---|---|---|---|---|
| FIX3 | Prior de masa −0,75 ± 3,75 (regla 5,75), masa monoisotópica de MassBank y borde −4,6 ppm de la VT | Cada arreglo se midió fuera de línea por el lado de la verdad (A2(a), EXTLIB-MB: +11 promociones correctas y 0 equivocadas en NP) | 58860995 = 0,509; por el desempate, por encima de los clones de la base | En la pila; ambos finales |
| GEN v1 | Estructura de FRIGID con la huella de M050 en el puesto 2, solo en el grupo que la VT no toca | R10b: proyección +0,019 con la regla elegida; en el estrato NP de R10b, coste −0,0005 a −0,0015 en las listas reales | 58833337 = 0,509 (no informa) | En la pila. El final prudente puede llevarla en el puesto 3 (variante sin medir) |
| A1, vista fusionada | Ítem fusionado de cada polaridad solo con el aducto mayoritario | 250 NP, FPNet fold-safe: global +0,0077 [+0,0002; +0,0168], top-1 +4/−0; afectadas +0,026 [−0,005; +0,062] (no pasó su criterio) | **Dentro de la VT: 58962144 = 0,506 (−0,003)** | Fuera de la VT. E1 (Codex) solo informaría para otros canales |
| Nivel 3 de ExtLib | MassBank con coseno 0,60–0,72, inserción en el puesto 3 en una celda tardía | E2 (26-nov): **no pasa**. En R10b, 0 aciertos nuevos en la mitad de confirmación y cambio de MRR ≤ 0 con todos los cortes. MassBank solo contiene el 1,7 % de las respuestas de R10b, así que la ganancia queda sin demostrar, no refutada. En los 250 NP aciertan 13 de 16, pero el 85,6 % de esas respuestas está en MassBank (experiments/extlib_tier3_20261126/RESULTS.txt) | — | Aparcada. Se reabre solo con un banco de los NP con las listas reales de la base |
| GEN v2, segundo hueco | Huella de M en el puesto 3, además de M050 en el 2 | E3 (26-nov), con la revisión: inalcanzable solo en el escenario de las listas NP de R10b, donde la respuesta casi nunca falta, en buena parte porque «NP anotado» allí significa estructura del catálogo. En todo el grupo débil es alcanzable si la precisión real es ≥ 0,30: harían falta unas 176 inserciones, o unas 726 con precisión 0,25 (experiments/gen_v2_p1_census_20261126/RESULTS.txt y ADENDA_REVISION_26NOV.txt) | — | No demostrada. Se mide sobre el panel P1 (3.032 identidades NP no vistas) junto con GEN v1 en el puesto 2 frente al 3; pod de ~3 USD, decide Arturo |
| APRIOR+ (brazo AVG) | Prior de patrón de aductos con un modelo entrenado también con pluskal_ms2, promediado con el público | 208 NP: +0,0019 [−0,0013; +0,0060] frente al público; R10: +0,0001 [−0,0019; +0,0019] (experiments/aprior_plus_20261123/run.log) | — | Solo audaz, y solo si sobra cupo después del 6-dic |
| Cola MIST | Reordenar solo los puestos 2–25 con la huella de M050 (sin tocar el líder) | R10b completo: +0,0076; su valor en el estrato NP nunca se calculó (research/senales_complementarias_20261124/informes_w1/history.md) | La sonda de líder MIST restó: 0,493 frente a 0,505 | Solo audaz, y antes hay que calcular su estrato NP |
| FAM-PROP | Edición química del líder identificado hacia vecinos espectrales del test, puestos 2–5 | 250 NP: 17 aciertos en 27 disparos en familias; dispara 0,23 veces por cada 100 listas en R10b | — | Aparcada hasta después del 6-dic |
| DOCLEAD | Prior de documentación a nivel de líder | Réplica en el kit +0,0169; la validación cruzada anidada da un IC95 que cruza cero | — | Aparcada: mueve líderes y no se envía tal cual |

## Descartadas por el tablero (como referencia, no se apilan)

| Señal | Banco fuera de línea | Tablero |
|---|---|---|
| EPRIOR (perfil de adquisición) | +0,018 con el líder fijo en enveda-180 | 0,482 frente a 0,495 (−0,013) |
| FM-TAIL (simuladores en la cola) | +0,015 en R10 | 0,502 frente a 0,505 (−0,003) |
| Sonda de líder MIST | +0,018 en R10b completo | 0,493 frente a 0,505 (−0,012) |
| Modelo de masa exacta como miembro del ensamble | +0,074 en el panel NP | 0,481 frente a 0,495 (−0,014) |
| VT reproducible (sin scorer-v2, x1full ni vtlp) | — (sonda de coste) | 0,491 frente a 0,509 (−0,018) |
| A1 dentro de la VT | +0,0077 global en 250 NP (FPNet sola) | 0,506 frente a 0,509 (−0,003) |

## Sin efecto visible en el tablero (26-nov, cada una frente a FIX3 = 0,509)

| Señal | Tablero |
|---|---|
| APRIOR con permiso para cambiar el líder (_AP_KEEP1 False) | 0,509; sin cambio de puesto dentro del bloque |
| GEN con compuerta 0,8 | 0,509; sin cambio de puesto |
| FIX3 sin GEN | 0,509; sin cambio de puesto (GEN sigue sin efecto medible) |

## Reglas para apilar

1. Una capa nueva por envío, siempre sobre la pila vigente. Varias pueden enviarse el mismo día, porque se puntúan en paralelo.
2. **Final prudente:** solo capas que pasaron su compuerta, con lectura emparejada ≥ −0,001 y que no muevan líderes.
3. **Final audaz:** además, señales con signo favorable aunque el IC roce el cero, si su lectura individual no es negativa (≥ −0,002) y la pila completa lee ≥ prudente − 0,002.
4. Ninguna capa puede llevar la corrida por encima de 7,5 h ni el notebook por encima de 1 MiB (el código propio va en datasets).
5. Lectura por desempate: si una capa sube al equipo dentro de su bloque redondeado, es una mejora del puntaje exacto. Si no lo sube, no se sabe si es igual o peor.
