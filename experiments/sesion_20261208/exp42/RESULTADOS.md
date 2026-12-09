# ¿Los fragmentos del núcleo resuelven los empates de Exp38?

**Ninguna propuesta única fue correcta.** Un congénere experimental redujo el empate de daphneodorin D en MFSA de 17–88 a 1–3. El control con un espectro vecino también dio 1–3 con la misma referencia. La disponibilidad de esa referencia sola dejaba 1–12. Las estructuras correctas de daphneodorin F y G carecían de una referencia compatible para el núcleo. MFSA no tiene replay completo de 0,531. [Rangos y controles por consulta](results.json)

| Panel | Total | Con hipótesis de acilo | Genina con referencia, consultas | Genina con señal real / donante | Congénere con referencia, consultas | Congénere con señal real / donante |
| --- | ---: | ---: | ---: | --- | ---: | --- |
| Rypar | 43 | 10 | 0 | 0 / 0 | 0 | 0 / 0 |
| CIeaD | 200 | 42 | 11 | 5 / 1 | 9 | 4 / 0 |
| Myco | 51 | 11 | 4 | 1 / 1 | 5 | 1 / 1 |
| MFSA | 40 | 21 | 4 | 0 / 0 | 7 | 1 / 1 |

La señal real de genina produjo un líder incorrecto en CIeaD y otro en Myco. El brazo de congéneres produjo un líder incorrecto en Myco, igual en número al control donante. La inserción al final mantuvo el MRR de 0,531 en Rypar, CIeaD y Myco. [Resultados congelados](freeze.json)

Para DA24, la vista real coincidió en 35 fragmentos residuales, con coseno inverso 0,744 y 81,0 % de intensidad residual explicada. La vista donante de DA25 coincidió en 39 fragmentos, con coseno 0,726 y cobertura 60,0 %. Ambas retienen tres identidades empatadas. Ese resultado es compatible con fragmentación conservada de la familia. La prueba no muestra que el espectro propio permita preferir la conectividad correcta frente a los isómeros restantes.

Los índices buscaron perfiles experimentales en train y en las dos referencias congeladas con vectores de picos. Rypar tenía dos módulos con algún congénere medido, pero ninguno pasaba para la vista el requisito de aducto y otro acilo. La limitación combina falta de referencia del núcleo exacto y falta de discriminación en los candidatos respaldados. Se ejecutaron ambas búsquedas en CPU. [Índice de geninas](index_receipt.json) · [Índice de congéneres](congener_receipt.json)

```text
python -B exp42/index.py
python -B exp42/congener_index.py
python -B exp42/score.py
python -B exp42/evaluate.py
```

## ICEBERG residual en los grupos protonados completos

El runner de Exp37 simuló **2.858 de 2.858 estructuras** a 20, 40 y 60 eV. Se completaron los 68 grupos congelados, sin coincidencias con los perfiles reutilizables que tenían recibo y pesos verificables. La ejecución usó ocho lotes en la GPU local. [Protocolo](ICE.md) · [Perfiles y hashes](ice/profiles_freeze.json)

| Panel | Grupos positivos completos | Identidades correctas en los grupos | Líderes residuales reales | Líderes residuales del donante | Líderes correctos |
| --- | ---: | ---: | ---: | ---: | ---: |
| Rypar | 1 | 0 | 0 | 0 | 0 |
| CIeaD | 36 | 0 | 16 | 7 | 0 |
| Myco | 11 | 0 | 3 | 2 | 0 |
| MFSA | 20 | 3 | 0 | 1 | 0 |

En MFSA, las conectividades de daphneodorin D y F obtuvieron tres coincidencias residuales por vista. Daphneodorin G obtuvo ocho, con coseno inverso de 0,425 frente al mínimo fijado de 0,65. En el conjunto MFSA, 390 de las 517 parejas hipótesis–vista tuvieron cuatro fragmentos concordantes. Ocho superaron además el coseno y ninguna explicó el mínimo de intensidad residual. La comprobación posterior no cambió umbrales ni listas. [Cota de cobertura](ice/coverage_ceiling.json) · [Resultados pareados](ice/results.json) · [Desglose de compuertas](ice/diagnostics.json)

El brazo simulado no produjo una identificación correcta única ni un cambio de MRR frente a 0,531. El grupo de MFSA que sí se estrechó con un congénere experimental conservó el mismo empate bajo el control donante. Estos paneles no muestran que la señal residual permita seleccionar la conectividad correcta con una sola propuesta.

```text
python -B exp42/ice_prepare.py
python -B exp42/ice_run.py
python -B exp42/ice_score.py
python -B exp42/ice_evaluate.py --coverage-only
python -B exp42/ice_evaluate.py
python -B exp42/ice_diagnostics.py
```
