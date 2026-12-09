# Corrección de FLARE y sensibilidad de las estructuras

La corrección conserva como tokens separados los picos con una misma subfórmula y fija 1,1 en la primera aparición del precursor. También excluye SMILES multicomponente al principio del procesamiento. La comparación con el cargador original y los archivos congelados detecta las secuencias corregidas en 0/36 vistas Rypar, 2/140 CIeaD y 9/38 Myco. Las identidades de candidatos y sus rangos ISDB coinciden en todas las consultas con la primera corrida. [Protocolo congelado](CORRECCION.md) · [Verificación](verify_correction.py) · [Entradas](corrected/input_freeze.json)

| Panel | Pares consulta-identidad | Pares con estereoquímica explícita aplicada | Pares con varios tautómeros | MRR directo archivado | MRR directo corregido | MRR estéreo | MRR tautómeros |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Rypar | 3.775 | 75 | 474 | 0,05236 | 0,05236 | 0,05253 | 0,05920 |
| CIeaD | 17.430 | 280 | 1.834 | 0,15970 | 0,15970 | 0,15565 | 0,15413 |
| Myco | 3.912 | 114 | 565 | 0,11205 | 0,11235 | 0,10511 | 0,10203 |

El MRR directo usa el total de consultas de cada panel. Los brazos estéreo y tautómero aumentan el MRR directo de Rypar y lo reducen en CIeaD y Myco. La mejora directa más grande en Rypar no produjo nuevos primeros puestos correctos ni nuevos top 25 directos. [Huella de las nueve salidas CPU](corrected/prediction_freeze.json)

La corrección principal dejó iguales todas las listas finales para la política FLARE + ISDB sobre 0,531 y sobre ICEBERG + ISDB. En los scores directos de Myco cambió dos líderes y cinco rangos de la verdad. La diferencia máxima en consultas con tokens corregidos fue 0,02084. En las consultas con tokens iguales, la diferencia máxima de CPU frente a la corrida archivada fue `2,09e-7`. [Comparación pareada](corrected/comparison.json)

| Panel | Referencia | Δ MRR corregido | Δ MRR estéreo | Δ MRR tautómeros | Δ MRR control de fórmula sola |
| --- | --- | ---: | ---: | ---: | ---: |
| Rypar | Ambas bases | −0,01163 | −0,01163 | −0,01163 | 0,00000 |
| CIeaD | 0,531 | +0,01131 | +0,00714 | +0,00250 | +0,00917 |
| CIeaD | ICEBERG + ISDB | +0,00881 | +0,00464 | 0,00000 | +0,00250 |
| Myco | Ambas bases | 0,00000 | 0,00000 | 0,00000 | 0,00000 |

Ningún brazo ganó ni perdió una identidad de top 25 en las dos bases. El aumento de CIeaD fue por reordenamiento. El control de fórmula sola obtuvo una parte del aumento y permaneció igual al aplicar las dos sensibilidades. [Rypar](corrected/rypar_paired.csv) · [CIeaD](corrected/ciead_paired.csv) · [Myco](corrected/myco_paired.csv)

```text
python -B exp32/prepare.py --sensitivities
python -B exp32/verify_correction.py
python -B exp32/worker.py --backend dense --device cpu --panel all
python -B exp32/compare_correction.py
```
