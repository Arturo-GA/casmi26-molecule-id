# Investigación para la arquitectura (corte: 4-oct-2026)

Síntesis de tres fuentes, leídas con una sola pregunta: qué regla concreta cambia el
pipeline.

1. **Literatura construida sobre las librerías de NIST** (cómo busca NIST, cómo limpia
   sus espectros, qué se midió sobre NIST17/20/23) y sobre las librerías abiertas que
   sí están en `train.parquet`.
2. **Foro y notebooks públicos de la competencia** hasta el 4-oct. `docs/RESEARCH.md`
   cubre hasta el 17-sep; el leaderboard pasó de 0.34 a 0.47 desde entonces.
3. **El código público con el que Enveda generó `enveda-180`**, la librería del mismo
   instrumento que el test.

Aquí no hay datos de NIST ni de ninguna librería comercial: solo reglas, parámetros y
resultados publicados.

> **NIST está prohibido.** El host lo dijo sin matices: cualquier solución que use
> NIST o un modelo entrenado con NIST queda descalificada, porque su licencia impide
> redistribuir la librería y sus derivados, incluidos pesos de modelos. Lo mismo vale
> para METLIN y las librerías de fabricantes. La lista de qué modelo se entrenó con
> qué está en [09-modelos-y-licencias.md](09-modelos-y-licencias.md).

## Índice

| Archivo | Para qué etapa del pipeline |
|---|---|
| [REGLAS.md](REGLAS.md) | checklist priorizado de todo lo demás: empezar por aquí |
| [01-estado-competencia.md](01-estado-competencia.md) | dónde está el LB, la receta pública de 0.415, lo que otros ya midieron, lo que dijo el host |
| [02-conocer-los-datos.md](02-conocer-los-datos.md) | cómo se generó cada librería y el test; etiquetas sucias |
| [03-preprocesamiento-espectros.md](03-preprocesamiento-espectros.md) | piso de intensidad, ruido, precursor, tolerancias, pesos |
| [04-busqueda-y-analogos.md](04-busqueda-y-analogos.md) | búsqueda de identidad y búsqueda híbrida de NIST; análogos; ΔM |
| [05-masa-aductos-formula.md](05-masa-aductos-formula.md) | masa neutra, aductos, fórmula, subfórmulas de fragmentos |
| [06-fragmentacion-e-isomeros.md](06-fragmentacion-e-isomeros.md) | el cuello de botella: separar isómeros; reglas de fragmentación; simuladores |
| [07-ranking-priors-fusion.md](07-ranking-priors-fusion.md) | prior de popularidad, fusión de motores, compuertas, clase 3 |
| [08-validacion.md](08-validacion.md) | cómo medir sin engañarse |
| [09-modelos-y-licencias.md](09-modelos-y-licencias.md) | qué modelo o base se puede usar |
| [BIBLIOGRAFIA.md](BIBLIOGRAFIA.md) | todas las fuentes con DOI o enlace |
| [tablas/](tablas/) | aductos, pérdidas neutras, ΔM entre análogos, iones diagnóstico (CSV) |

## Cómo está marcada la evidencia

- **[LB]** medido en el leaderboard público por otro equipo.
- **[foro]** medido por otro participante en su propia validación.
- **[paper]** publicado; **[código]** leído en un repositorio público.
- **[lectura]** inferencia nuestra: es una hipótesis, hay que medirla.

Los números de terceros son de sus autores. Nada de esto fue medido por nosotros.

## Lo que más cambia la arquitectura

1. **El corte de medalla es otro.** Bronce 0.411, plata 0.416, oro 0.426 en el LB
   público, con 2 463 equipos y cientos de forks apretados en 0.017. El LB público son
   ~130 moléculas: la tabla privada va a barajar ese pelotón.
2. **El problema es de isómeros, no de recall.** En tres análisis independientes, el
   candidato que le gana a la respuesta tiene su misma fórmula ~98 % de las veces, y
   separarlos perfectamente cerraría el 95 % del hueco de clase 2. La masa y la fórmula
   ya no separan nada: hace falta evidencia que "vea" la conectividad.
3. **Lo que sí movió el LB**: simuladores de espectro (ICEBERG, GLACIER) reordenando
   dentro de cada grupo de la misma fórmula (≈ +0.013) y un prior de popularidad de
   PubChem (≈ +0.014). Ambos son la versión moderna de dos ideas con más de una década de
   literatura: comparar contra el espectro predicho del candidato, y preferir los
   compuestos que ya se han estudiado.
4. **La búsqueda híbrida de NIST es el canal de análogos bien hecho**: reparte la
   abundancia de un pico entre su versión directa y su versión desplazada, no limita
   ΔM, funciona mejor a baja energía y saca información de toda la lista de hits, no
   solo del primero.
5. **El piso de intensidad se decide por canal.** El 93 % de los picos del test está
   por debajo del 1 % del pico base. La consulta timsTOF es ruidosa; la librería
   curada no, y limpiarla más la empeora.
6. **Los pesos por m/z no sirven en MS/MS** y los de intensidad hay que apagarlos
   cuando un pico domina el espectro, que es justo el caso de los glicósidos.
7. **La validación con `enveda-np-examples` engaña**, y también borrar la respuesta
   del pool para simular clase 3 (sobreestima ~3×). Agrupar por la clave del scorer,
   medir en un panel de isómeros y no creer ganancias menores de 0.03.
8. **Generar candidatos resta antes de sumar.** Un generador amplio costó 0.024. Solo
   con inserción protegida (puestos de cola, compuerta por confianza de librería).
9. **Hay un desfase de ~0.5 mDa en modo positivo** por la calibración de Enveda.
   Irrelevante a 0.01 Da; importa si se asignan fórmulas a fragmentos.
10. **No depender de la fuga de `molecule_id`** que usan los notebooks de 0.417.

## Regenerar las tablas

```bash
python tools/build_research_tables.py
```

Las masas se calculan desde la fórmula; no hay ningún valor escrito a mano.
