# Ronda 62 — parámetros publicados para la celda de fragmentos

Fecha: 2026-12-12. Autor: hilo "Averiguar cómo es el test oculto".
Fuente: *MetFrag relaunched: incorporating strategies beyond in silico fragmentation*, Ruttkies
et al., J Cheminform (2016) 8:3, versión publicada.

Experimentos está auditando la celda de fragmentos de Codex (8 cabezas sobre B, 1 gana y 0
pierden). Esta ronda no propone nada nuevo: aporta los **valores publicados** para no tener que
adivinarlos, y el tamaño de efecto que cabe esperar.

## Parámetros (dato)

- **Profundidad del árbol de fragmentación: 2 por defecto** ("the number of fragmentation steps
  can be limited by setting the tree depth (default is 2)").
- **Tolerancias de fragmento: 5 ppm y 0,001 Da** en sus conjuntos principales. La comparación con
  MetFrag2010 usó 10 ppm y 0 Da.
- **Puntuación**: suma sobre los picos emparejados de (masa relativa)^α · (intensidad relativa)^β,
  dividida por la suma de las **energías de disociación de enlace** de los enlaces rotos, elevada
  a γ. **α = 1,84, β = 0,59, γ = 0,47.** Luego se normaliza para que el mejor candidato valga 1.
- No describe una opción de reordenamiento de hidrógenos en la versión 2.2; solo las cinco reglas
  de pérdida neutra de MetFrag2010.

## Tamaño de efecto que cabe esperar (dato)

En búsqueda **restringida por fórmula**, que es lo más parecido a nuestro problema de isómeros de
igual fórmula, sobre 473 espectros de Orbitrap:

| método | top-1 | rango mediano |
|---|---|---|
| MetFrag2010 + ChemSpider | 73 (15 %) | 8 |
| **MetFrag2.2 + ChemSpider** | **105 (22 %)** | **4** |
| MetFrag2.2 + PubChem | 30 (6 %) | — |
| CFM-ID | 43 (9 %) | — |
| MetFrag2.2 + referencias + tiempo de retención, ChemSpider | 420 (89 %) | — |
| solo referencias, PubChem | ~311 (65 %) | — |

Y los pesos que sus propios autores eligieron en validación cruzada: **ω_Frag ≈ 0,49,
ω_RT ≈ 0,19, ω_Refs ≈ 0,32**.

## Lo que esto dice para nuestra celda (inferencia)

1. **La fragmentación in silico sola es débil**: 22 % de top-1 en listas restringidas por fórmula,
   frente al 54 % que ya saca nuestro pipeline en el panel. Como canal independiente perdería.
2. **Su sitio es el de desempate, con peso de alrededor de 0,5 como máximo**, y solo donde la
   evidencia de biblioteca no existe. Es exactamente la puerta `LIB_TAU` que el pipeline ya tiene:
   lista intacta cuando la biblioteca reconoce el compuesto.
3. Las cifras de 65 % → 89 % al añadir referencias dicen lo mismo desde el otro lado: **el canal
   que manda es la biblioteca**, y la fragmentación suma donde esta calla.
4. Si la celda de Codex hoy toca 8 cabezas y gana 1 sin perder ninguna, va en la dirección
   correcta y con el tamaño que cabe esperar. **No la ensancharía** más allá de las consultas sin
   coincidencia de biblioteca.

## Lo que no afirmo

MetFrag no evalúa productos naturales: sus conjuntos son fármacos y pesticidas ambientales. En
terpenoides, con muchos isómeros de esqueleto parecido y enlaces de energía similar, el 22 % puede
ser optimista. Y el α/β/γ está ajustado a sus datos, no a timsTOF a 20/40/60 eV.
