# Ronda 52 — la clave inestable, acotada: NO hace falta gastar puestos (cierra la ronda 46)

Fecha: 2026-12-12. Autor: hilo "Averiguar cómo es el test oculto".
Scripts: `estabilidad_clave_prueba.py` (24 estructuras, 9 clases) y `clave_mayoria_prueba.py`
(reparto de claves en los casos sospechosos). RDKit 2026.03.3, la versión que fija el scorer.

## Pregunta

La ronda 46 encontró que un tanino poligaloílo da **5 claves distintas** según el tautómero de
partida. Si eso fuera frecuente, perderíamos aciertos con la estructura correcta escrita "mal", y
la mitigación (meter formas alternativas en puestos libres) costaría puestos. Hacía falta saber
tres cosas: cuán frecuente es, si hay un detector barato, y si nuestra forma de partida es la
buena o la mala.

## Medido

**Primero: `MaxTransformsReached` no sirve como señal de riesgo.** 6 de 24 estructuras alcanzan el
cap del enumerador y solo 1 de esas 6 es inestable. Quercetina (363 tautómeros), antocianidina
(326), rutina (162), tetraciclina (195) alcanzan el cap y dan **1 sola clave**. La regla de la
ronda 46 ("cap alcanzado = riesgo") era demasiado gruesa y la retiro.

**Segundo: `Canonicalize` es idempotente en las 24.** Aplicarlo dos y tres veces da el mismo
SMILES siempre. Un test de 3 puntos (original + primer tautómero + último) tampoco detecta
ninguno de los dos casos inestables: los tres puntos caen en la clave mayoritaria. **No hay
detector barato.** Detectar de verdad cuesta enumerar y canonicalizar 200 tautómeros:
0,7-2,2 s por candidata. Sobre 15.175 puestos son 5-9 horas a un hilo. **Inasumible.**

**Tercero, y es lo que cierra el asunto: en los dos casos inestables, la clave de la forma
original ES la mayoritaria.**

| caso | tautómeros | claves | cuota de la mayoría | ¿la forma original da la mayoritaria? |
|---|---|---|---|---|
| tanino galoílo ×3 C21H14O15 | 857 | 5 | 0,76 | **sí** |
| fragmento tipo vancomicina | 433 | 10 | 0,81 | **sí** |
| trigaloílo | 847 | 2 | 0,99 | sí |
| rutina, quercetina, antocianidina, tetraciclina, naringenina, digaloílo | 42-363 | 1 | 1,00 | sí |

Reparto del tanino: HEUJCYWSYODULX 151, LQLQPTVBABCNAY 17, ZGRWPAOCFUHARN 17,
MLXDKVRDAOOBFG 13, RSRHRBYDAKVCPC 2.

## Conclusión

El riesgo **no** es que la clave sea azarosa. La clave es estable para la forma publicada: tanto
nuestra candidata como la estructura de la solución salen de SMILES canónicos de catálogo, y
ambas caen en la clave mayoritaria. **La mitigación de la ronda 46 —reservar puestos para formas
tautoméricas alternativas— no hace falta y no debe gastarse ni un puesto en ella.** Lo doy por
cerrado.

## Lo único accionable que sale de aquí

**Regla operativa: no reescribir los SMILES de las candidatas.** El string que va al CSV tiene
que ser el del pool, byte a byte. Si algún paso del pipeline los regenera pasando por una
normalización tautomérica propia, puede aterrizar en una forma minoritaria y perder un acierto que
ya teníamos. En el tanino, caer en la segunda forma más común en lugar de la mayoritaria convierte
un acierto en un fallo (1,0 → 0,0 de MRR en esa molécula).

Comprobación barata para el hilo de experimentos, minutos: `diff` entre los SMILES del CSV final y
los del pool, por clave de fila. Si coinciden exactamente, no hay nada que hacer.

## Nota de coste para mañana

Calcular la clave de la métrica cuesta **85 ms de media y hasta 467 ms** por SMILES en esta
máquina. `herramientas/validar_envio.py`, que canonicaliza todo el envío, tardará del orden de
**20 minutos** sobre 15.175 puestos. No es un cuelgue: hay que lanzarlo con tiempo antes del
envío, no a última hora.
