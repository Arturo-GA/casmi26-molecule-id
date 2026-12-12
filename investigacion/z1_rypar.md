# Z-1, castigo por intensidad no explicada: cerrado, y por el lado que importa

**Resultado: gana 1 de 10 y rompe 6 de 7. El umbral era ganar 6 o más y perder 1 o menos.** No se acerca,
y lo decisivo no es que gane poco, sino que **rompe cabezas que hoy están bien**.

Implementado desde la especificación, no reutilizando código del pipeline:
`score = (intensidad explicada − intensidad no explicada) / total`, con fragmentos alcanzables cortando
1 o 2 enlaces simples acíclicos, desplazamientos de hidrógeno de −2 a +3, y tolerancia
`max(0,004 Da, 15 ppm)`. Panel Rypar, 43 consultas, 33 con espectros y etiqueta utilizables. 57 s de CPU.

| Cohorte | n | Resultado |
|---|---:|---|
| Rescatables: verdad en puestos 2–13, misma fórmula que un líder equivocado | 10 | **Z-1 prefiere la verdad en 1** |
| Control: líder ya correcto con rival de la misma fórmula en el top 25 | 7 | **Z-1 rompería 6** |

## Por qué falla, que es lo interesante

**Siete de las diez consultas rescatables dan empate exacto**: el líder y la verdad obtienen la misma
puntuación con todos los decimales (por ejemplo +0,9769 y +0,9769). No es casualidad: dos isómeros de la
misma fórmula tienen conjuntos de masas de fragmentos casi idénticos a 15 ppm, así que **esta
puntuación no puede distinguirlos por construcción**. Y donde no empata, suele estar saturada: los
valores viven entre +0,74 y +0,99, de modo que las diferencias quedan dentro del ruido de qué picos
quedaron sin explicar.

El control lo confirma desde el otro lado: entre los rivales de una lista de 25 **casi siempre hay
alguno que explica más intensidad que la verdad** — tres de los seis que romperían están en los puestos
14, 19 y 25. Un castigo por intensidad no explicada premia a la estructura con más enlaces cortables, no
a la correcta.

**Conclusión: cerrado.** Es la tercera vez que una regla basada en fragmentos no distingue isómeros en
este panel (la de Codex no movía ninguna cabeza sobre nuestra B, y el reordenador del propio pipeline
está apagado con `PROVENANCE = False`). El patrón ya es informativo por sí mismo: **la señal de
fragmentos, tal como la sabemos calcular sin entrenar nada, no separa isómeros de la misma fórmula.**
