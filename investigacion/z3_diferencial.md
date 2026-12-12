# Z-3, evidencia diferencial de fragmentos: falla igual, y explica por qué se cierra la línea

**Gana 1 de 10 y rompería 6 de 7 cabezas correctas. Criterio: ganar 6 o más y perder 1 o menos. FALLA.**
Mismo panel Rypar, mismo protocolo que Z-1, 57 s de CPU.

Implementado desde la especificación: fragmentación de 2 cortes, ventana 60 ≤ m/z ≤ precursor − 5, peso
`intensidad^0,59 · exp(−coste/150)` y **solo las masas exclusivas** de cada candidata frente a su rival de
la misma fórmula, sin el peso de masa de MetFrag. El coste en unidades de 100 por enlace roto (1 corte
pesa 0,51 y 2 cortes 0,26); lo digo explícito, aunque el signo que decide el criterio no cambia con
ninguna escala monótona del coste.

| Cohorte | n | Resultado |
|---|---:|---|
| Rescatables: verdad en 2–13 con la misma fórmula que un líder equivocado | 10 | **favorece la verdad en 1** · **6 empates exactos** |
| Control: líder correcto con rival de la misma fórmula en el top 25 | 7 | **rompería 6** |

## El hallazgo que cierra la línea

Z-3 fue diseñado **precisamente** para arreglar el fallo de Z-1: Z-1 empataba porque dos isómeros
comparten casi todas sus masas de fragmentos, así que Z-3 tira las compartidas y puntúa solo lo que las
distingue. **Y sigue empatando en 6 de 10.** Un empate exacto aquí significa algo muy concreto y
definitivo:

> entre esas dos estructuras **no hay ni un solo pico observado que una explique y la otra no**, a
> `max(0,004 Da, 15 ppm)`, con cortes de 1 y 2 enlaces y desplazamientos de H de −2 a +3.

No es que la función de puntuación sea mala: **es que los espectros no contienen la información**. Donde
sí hay masas exclusivas, favorecen al líder equivocado (−0,25 y −0,12), y en el control los rivales ganan
por mucho (+1,08, +0,74, +0,37): quien tiene más enlaces cortables explica más picos exclusivos, lo cual
no tiene nada que ver con ser la estructura correcta.

## Cierre

Cuatro reglas de fragmentos, cuatro fracasos, por el mismo motivo:

| Regla | Resultado |
|---|---|
| Fragmentos entre isómeros (Codex) | 0 cabezas movidas de 607 sobre nuestra B; su ganancia venía de la popularidad |
| Reordenador del propio pipeline (celdas 09/12) | apagado de fábrica con `PROVENANCE = False`; nunca corrió |
| Z-1, castigo por intensidad no explicada | gana 1 de 10, rompe 6 de 7; 7 empates exactos |
| Z-3, evidencia diferencial exclusiva | gana 1 de 10, rompe 6 de 7; 6 empates exactos |

**Línea de fragmentos cerrada.** La conclusión transferible, y vale para lo que queda de competición: la
señal de fragmentos calculada sin entrenar nada **no distingue isómeros de la misma fórmula en este
panel**, y el cuello de botella no está en cómo se puntúa, sino en que los picos observados no separan
esas parejas. Cualquier intento futuro por esta vía necesita información que estos espectros no tienen.
