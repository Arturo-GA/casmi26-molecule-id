# A64: ¿las verdades fuera del top 25 fallan por un error de aducto o por fragmentación en fuente?

**Fecha:** 2026-12-12 · CPU, minutos, sin descargas. **Conclusión: no. La línea se cierra, y se cierra
por el resultado más limpio posible: la masa ya cuadra en todas.**

> **Actualización del 2026-12-13: ya son las 82, no 42.** El punto 2 de abajo —«solo 42 de las 82 son
> medibles»— **queda superado**. Los SMILES que faltaban sí estaban en la máquina, en los ficheros de
> etiquetas de los propios paneles (`exp03/panel/ciead`, `exp07/myco_panel`, `exp03/panel`, `exp29`,
> `exp83/panel`, `exp92`); mi búsqueda original solo miraba `baseline/historical_*_inputs` y los
> parquet `*_ranked`. El mapa completo está guardado en `investigacion/mapa_inchikey14_smiles.json`
> (1136 claves) y `a64_masas.py` lo carga primero.
>
> **Rehecho sobre las 82 de 82 (100 %, cero exclusiones), 121 espectros, aductos `[M+H]+` 77 y
> `[M-H]-` 44:**
>
> | hipótesis | aducto declarado | cualquier aducto |
> |---|---|---|
> | **tal cual** | **82 de 82** | 82 |
> | agua −18,0106 | 0 | 76 |
> | amoníaco −17,0265 | 0 | 0 |
> | dos aguas −36,0211 | 0 | 0 |
> | hexosa −162,0528 | 0 | 0 |
> | desoxihexosa −146,0579 | 0 | 0 |
> | pentosa −132,0423 | 0 | 0 |
> | *control falso 18,5* | **0** | **0** |
> | *control falso 20,1* | **0** | **0** |
> | *control falso 150,0* | **0** | **0** |
>
> Por subpanel, con el aducto declarado y sin desplazamiento: ciead **37/37**, rypar **21/21**, myco
> **12/12**, mfsa **5/5**, mycoext **7/7**. Los tres controles falsos siguen devolviendo 0, así que la
> prueba discrimina. El 76 de la fila del agua es la misma degeneración explicada más abajo, ahora con
> el número grande: `[M+H-H2O]+` está exactamente a −18,010565 de `[M+H]+`, así que esa casilla cuenta
> aductos, no pérdidas de agua.
>
> **La conclusión no cambia, se fortalece: 82 de 82, sin una sola excepción y en los cinco
> subpaneles.** Ninguna de las verdades que se nos escapan falla por masa ni por aducto. El fallo es
> de recuperación y de orden. Y el dato operativo sigue en pie: **40 de las 82 no aparecen en ninguna
> lista de candidatas**, así que para esas 40 no hay nada que reordenar.

## Límites declarados antes de los conteos

1. **Son 82, no 85.** El recuento de 85 se hizo contra el replay final `w_base/submission.csv`. Medido
   contra **arm1**, que es el replay que corresponde al envío público 0,532, son **82**.
2. **Solo 42 de las 82 (51 %) son medibles.** `labels607.json` guarda la verdad como InChIKey14, y de
   una InChIKey no se puede calcular una masa. Hubo que recuperar un SMILES por verdad cruzando la
   clave contra los ficheros de etiquetas que llevan ambas cosas (24 543 claves reunidas). **Las 40
   restantes quedan excluidas, no descartadas en silencio**: son precisamente las que no aparecen en
   ninguna lista de candidatas, así que no hay SMILES en ninguna parte de esta máquina.
3. Las 42 medibles tienen 60 espectros, con aductos `[M+H]+` 41 y `[M-H]-` 19.

## Resultado

Dentro de **20 ppm**, sobre las 42 moléculas:

| Hipótesis | con el aducto declarado | con cualquier aducto |
|---|---:|---:|
| **tal cual (sin desplazamiento)** | **42 de 42** | **42 de 42** |
| agua 18,0106 | 0 | 41 ⚠️ |
| amoniaco 17,0265 | 0 | 0 |
| dos aguas 36,0211 | 0 | 0 |
| hexosa 162,0528 | 0 | 0 |
| desoxihexosa 146,0579 | 0 | 0 |
| pentosa 132,0423 | 0 | 0 |
| *control falso 18,5* | 0 | 0 |
| *control falso 20,1* | 0 | 0 |
| *control falso 150,0* | 0 | 0 |

Por subpanel, con el aducto declarado y sin desplazamiento: **ciead 28 de 28, rypar 4 de 4, myco 10 de
10.** Entre las medibles no quedó ninguna de mfsa ni de mycoext.

**Los controles falsos dan cero, así que la prueba discrimina.** Pero eso no sostiene la hipótesis,
porque lo que gana es «tal cual».

## ⚠️ El 41 de la fila del agua es un artefacto de mi propio diseño, no un hallazgo

`[M+H-H2O]+` es uno de los siete aductos del test visible, y su desplazamiento respecto a `[M+H]+` es
**exactamente −18,010565**. Así que al sumar un agua a la masa objetivo y permitir «cualquier aducto»,
las mismas 41 moléculas vuelven a cuadrar trivialmente por construcción. **No es evidencia de pérdida
de agua: es una degeneración entre dos de mis hipótesis.** Lo digo porque un lector que viera solo el
41 concluiría lo contrario de lo que los datos dicen.

## Qué significa

**En las 42 verdades medibles que quedan fuera del top 25, el precursor observado y el aducto
declarado son ya consistentes con la masa de la verdad, dentro de 20 ppm, sin ningún
desplazamiento.** No hay error de aducto que corregir y no hay hueco de masa que explicar.

Eso quita una explicación de encima y refuerza la que ya había medido: el fallo de esas listas **no
es de masa sino del conjunto de candidatas y de su ordenación**. Encaja con lo que mostró
`pool_bajo25.md`: de las que están en el pool, 12 de 21 no tienen puntaje de ningún motor, y el barrido
de profundidad D ∈ {25, 40, 60, 100, pool} dio ΔMRR exactamente +0,00000 con IC [0, 0] — la causa es
el puntaje ausente, no la profundidad ni la masa.

**Línea cerrada.** Lo que queda abierto, y es donde conviene gastar el esfuerzo, es que **40 de 82 no
aparecen en ninguna lista de candidatas**: ahí el problema es de recuperación, no de reordenación.

Reproducir: `exp102/a64_masas.py` → `exp102/a64_masas.log`.
