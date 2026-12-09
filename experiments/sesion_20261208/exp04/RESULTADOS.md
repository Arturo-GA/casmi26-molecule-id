# Exp04. Árboles experimentales MS³ e isómeros

El registro completo de MSnLib v8 cubre 0 de 200 identidades nuevas CIeaD y 0 de 43 identidades Rypar por la clave oficial de CASMI. El registro incluye 1 de 4 identidades de la reserva mediante NIHNP, con la misma fuente de adquisición de la consulta. Ese caso quedó fuera de la evaluación. De los 1.868 estándares CIeaD del control de adquisición cruzada, 1.210 aparecen en el registro completo y 810 en la unión NIHNP y TargetMol HTS NP. La presencia en el registro de compuestos detectados establece un límite previo de cobertura. El banco de árboles aptos es menor por disponibilidad de MS³ y coincidencia de masa y aducto. [Registro v8](https://doi.org/10.5281/zenodo.21105617), [protocolo](PROTOCOL.md), [censo](registry_coverage.json).

## Resultado principal. NIHNP y TargetMol, ambas polaridades

El banco de los cuatro archivos verificados contiene 4.651 raíces MS² y 20.115 ramas con barrido MS³ experimental. Ninguna de las 243 identidades de Rypar y CIeaD nuevos tiene su estructura exacta en ese banco. En el control cruzado CIeaD hubo 654 identidades exactas por clave y 639 elegibles por masa y aducto, de las 1.868 consultas. Las 639 están presentes en train oficial, aunque sus consultas proceden de una adquisición distinta a MSnLib. Entre ellas hubo 428 con otra conectividad de igual fórmula molecular en el mismo conjunto de candidatos; 411 tenían por lo menos dos ramas en alguna referencia elegida para la estructura correcta.

| Método | Top-1 en 428 consultas con isómero | MRR@25 | Top-25 |
|---|---:|---:|---:|
| MS² | 344 | 0,88958 | 428 |
| MS² y MS³ aplanado | 349 | 0,89620 | 428 |
| MS² y árbol MS³ | 352 | 0,90107 | 428 |
| MS² y vínculo MS³ permutado | 342 | 0,88736 | 428 |

El árbol ganó 0,00487 de MRR@25 frente al aplanado. El intervalo pareado de percentiles al 95% fue de −0,00195 a +0,01207. Hubo 10 mejoras de posición, 3 pérdidas y 415 empates, con tres primeros puestos adicionales netos. Frente al vínculo permutado, el cambio de MRR@25 fue +0,01371, con intervalo de +0,00241 a +0,02555 y diez primeros puestos netos. La prueba de adquisición cruzada favorece el vínculo real frente a la permutación. La ventaja incremental sobre los mismos picos aplanados es pequeña, su intervalo incluye cero y el orden se invierte al usar solo TargetMol negativo. El top-25 es idéntico. En el panel nuevo la ausencia de referencias exactas impide un rescate por esta vía. [Resultados del banco completo](results/full.json), [contrastes pareados](results/full.paired.json), [predicciones congeladas](results/predictions_full.manifest.json), [manifiesto del banco](data/trees_full.manifest.json).

## Primera ejecución. TargetMol negativo

Se verificó el MD5 oficial del MGF. De 1.991 barridos MS² y 10.693 barridos MS³ individuales utilizables por pureza y formato, se validaron 698 raíces con 3.292 ramas observadas. El banco confirma cero identidades exactas para los dos paneles nuevos. En CIeaD cruzado, 273 de 1.868 identidades tienen referencia en la ventana de masa y aducto. Las 273 están presentes en train oficial, con adquisiciones MS² y MS³ independientes de CIeaD. De ellas, 131 tienen una alternativa de igual fórmula molecular en el conjunto generado sin verdad.

| Método | Top-1, 131 con isómeros | MRR@25 | Top-25 |
|---|---:|---:|---:|
| MS² | 114 | 0,9310 | 131 |
| MS² y MS³ aplanado | 118 | 0,9475 | 131 |
| MS² y árbol MS³ | 117 | 0,9437 | 131 |
| MS² y vínculo MS³ permutado | 115 | 0,9361 | 131 |

El árbol quedó 0,00382 por debajo del aplanado en MRR@25. Cambió cinco posiciones respecto del aplanado, con dos mejoras y tres pérdidas. Frente al vínculo permutado, el cambio en MRR@25 fue +0,00763. Ambos intervalos pareados de percentiles al 95% incluyen cero. Los mismos picos MS³ aplanados alcanzaron el mejor top-1 y MRR en este banco. [Resultados congelados](results/targetmol_neg.json), [pares y percentiles](results/targetmol_neg.paired.json), [manifiesto de predicciones](results/predictions_targetmol_neg.manifest.json).

La relación experimental se apoya en la trayectoria de aislamiento exportada, el identificador completo del árbol, la energía MS² y la presencia del ion aislado en el MS² de referencia. El MGF carece del identificador de barrido físico padre cuando el nodo tiene repeticiones. CIeaD aporta sólo el MS² de consulta. La prueba mide transferencia entre adquisiciones e instrumentos para identidades conocidas por el banco, y el diseño no permite inferir rendimiento en estructuras inéditas ni comparar directamente dos árboles adquiridos en el mismo estándar.

## Sensibilidades de composición del banco

| Banco | Identidades con isómeros | MS² MRR@25 | Aplanado | Árbol | Permutado |
|---|---:|---:|---:|---:|---:|
| TargetMol negativo | 131 | 0,9310 | 0,9475 | 0,9437 | 0,9361 |
| NIHNP y TargetMol negativos | 268 | 0,9036 | 0,9130 | 0,9130 | 0,9066 |

Con ambas polaridades de TargetMol hubo 487 identidades cubiertas y 223 con isómeros. El cambio de MRR@25 del árbol frente al aplanado fue +0,00299, con intervalo pareado de percentiles al 95% de −0,00673 a +0,01420 y un top-1 neto adicional. Frente al vínculo permutado fue +0,01383, con intervalo de −0,00075 a +0,02915. [TargetMol ambas polaridades](results/targetmol.json), [contrastes pareados](results/targetmol.paired.json), [banco negativo combinado](results/negative.json).

## Reproducción

Desde la raíz del workspace, con el entorno de CASMI 2026 activo, `exp04/fetch.ps1` descarga o completa los cuatro MGF y comprueba los MD5 de Zenodo. `coverage.py` usa el registro de detecciones de MSnLib descargado en `external/`. Las auditorías de cobertura reciben etiquetas. El recuperador recibe solamente espectros ciegos y referencias. El manifiesto de predicciones se comprueba antes de puntuar.

```powershell
./exp04/fetch.ps1
python exp04/coverage.py
python exp04/trees.py --output exp04/data/trees_full.jsonl 20241003_nihnp_neg_msn.mgf 20250828_targetmol_hts_np_neg_msn.mgf 20241003_nihnp_pos_msn.mgf 20250828_targetmol_hts_np_pos_msn.mgf
python exp04/prepare_queries.py
python exp04/evaluate.py --query exp04/data/ciead_acquisition_blind.parquet --labels exp04/data/ciead_acquisition_labels.json --trees exp04/data/trees_full.jsonl --output exp04/results/coverage_replay.json
python exp04/compare.py --query exp04/data/ciead_acquisition_blind.parquet --trees exp04/data/trees_full.jsonl --output exp04/results/predictions_replay.jsonl
python exp04/evaluate.py --query exp04/data/ciead_acquisition_blind.parquet --labels exp04/data/ciead_acquisition_labels.json --predictions exp04/results/predictions_replay.jsonl --output exp04/results/replay.json
python exp04/paired.py exp04/results/replay.csv
```
