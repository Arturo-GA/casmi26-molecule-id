# Ronda 72 (parte 1) — Las 21 verdades que están en el pool por debajo del puesto 25

Fecha: 12-dic-2026. Dato confirmado con experimentos: de las **85** moléculas de las 357 limpias
cuya verdad no aparece en la lista final, **21 sí están en el pool** de candidatas y se quedan fuera
por el orden (caen por debajo del corte de 25), y **64 no están en ningún sitio** y exigirían
catálogo nuevo. Las dos tablas por molécula las está escribiendo la PC
(`investigacion\pool_bajo25.md`). Esto es la aritmética previa, para tener la puerta escrita antes de
verlas. Scripts: `rescate_pool_bajo25.py` y `coste_falsos_positivos.py`.

## Cuánto valen las 21

| si acaban en | ganancia de MRR | en milésimas |
|---|---|---|
| último puesto (25) | +0,00235 | 2,35 |
| puesto 20 | +0,00294 | 2,94 |
| puesto 12 (media de 6-25) | +0,00490 | 4,90 |
| puesto 5 | +0,01176 | 11,76 |
| puesto 2 | +0,02941 | 29,41 |
| primeras | +0,05882 | 58,82 |

Y **cuántas de las 21 hace falta acertar para ganar una milésima** (que vale +1,3 puntos de bronce,
ronda 70): 8,9 si acaban en el puesto 25 · 7,1 en el 20 · 4,3 en el 12 · 1,8 en el 5.

Techo de las 64 ausentes, para comparar: +0,17927, pero exige catálogo nuevo, no una regla de orden.

## La asimetría que decide el diseño de la regla

En las 21 buenas, **insertar cuesta cero**: la verdad no está en la lista, así que la candidata
desalojada no puede ser la verdad. Todo el riesgo está en los falsos positivos, y su coste depende
brutalmente de dónde inserte la regla:

| la regla inserta | pérdida de RR en la molécula | coste en MRR del panel | falsos positivos que tolera |
|---|---|---|---|
| de cabeza | 0,189614 | 0,00053113 | **2** |
| en el puesto 2 | 0,034152 | 0,00009566 | 10 |
| en el puesto 6 | 0,001006 | 0,00000282 | 348 |
| en el puesto 12 | 0,000352 | 0,00000099 | 994 |
| en el puesto 20 | 0,000090 | 0,00000025 | 3.866 |
| al final, puesto 25 | 0,000012 | 0,00000003 | 28.995 |

(la última columna es cuántos falsos positivos se comen la ganancia de rescatar 7 de las 21 al
puesto 20, +0,00098)

Esto da el diseño sin margen de duda:

- **Una regla que toque la cabeza necesita precisión casi perfecta:** dos falsos positivos se comen
  toda la ganancia. Está descartada de antemano, y además coincide con O-2, retirada en la ronda 54.
- **Una regla que inserte solo en la cola es prácticamente gratis:** tolera miles de falsos
  positivos. Puede ser tosca, generosa y barata, y aun así sumar.

## Puerta inscrita antes de ver las tablas

Una regla de rescate justifica un envío nuevo si cumple las cuatro condiciones:

1. **Inserta solo en la cola** (del puesto 20 al 25), nunca por encima del puesto 6, y **nunca
   cambia el puesto 1**. Verificable comparando los dos CSV con `divergencia_envios.py`.
2. **Rescata al menos 8 de las 21** en el panel limpio de 357 (una milésima de MRR, +1,3 puntos de
   bronce), medido sobre el replay, no sobre np250.
3. **Es reproducible y simple**: definida solo con lo que el test da (aducto, m/z del precursor,
   fórmula, canal de origen, puesto en el pool), sin pesos ajustados sobre el propio panel.
4. **No baja el top-1 ni el MRR en np250**, para no cambiar una cosa medida en limpio a costa de las
   memorizadas.

Si las tablas muestran que las 21 no comparten ningún rasgo capturable con lo del punto 3, la ronda
se cierra sin acción: la ganancia de 2 a 3 milésimas no justifica una regla ajustada a mano sobre 21
casos, que es exactamente la forma de sobreajustar un panel.

## Lo que espero encontrar, para poder equivocarme por escrito

Mi apuesta antes de ver las tablas, basada en las rondas 66 y 67: que una parte de las 21 son
moléculas del grupo ciego (todos sus espectros con aductos fuera del conjunto que puntúa el canal
COV, es decir solo negativas o `[M+NH4]+`), y que lo que las hunde no es un canal que las castigue
sino la **ausencia** de evidencia que las suba, de modo que quedan ordenadas solo por los priores de
popularidad y masa. Si es así, la regla no es de orden sino de cobertura, y es AD-3 otra vez, que ya
está en medición. Lo escribo ahora para que se vea si acerté o no cuando lleguen las tablas.
