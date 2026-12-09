# Experimento 2 · Pérdida de huellas frente a recuperación por masa

La evaluación usa moléculas de `enveda-np-examples` y el ajuste usa espectros de `enveda-180`, ambos del `train.parquet` oficial. El ajuste excluye las identidades canónicas y los esqueletos de Murcko presentes en el panel NP, incluso de los negativos de la pérdida contrastiva. Las moléculas acíclicas comparten el esqueleto vacío. Se usa un espectro por molécula de ajuste y hasta tres por molécula de evaluación.

El catálogo fijo se construye con las estructuras neutras monocomponente de todas las fuentes del train público excepto las filas de `enveda-np-examples`. Otras fuentes públicas del train pueden contener estructuras del panel. El buscador toma la unión de ventanas de ±10 ppm de los precursores observados, transforma mediante el aducto registrado y recupera por masa monoisotópica de las estructuras del catálogo. La identidad tautomérica deduplica candidatos. La ventana de ±20 ppm se evalúa con los mismos modelos como sensibilidad.

Las dos redes tienen la misma arquitectura y reciben los mismos espectros, con máximos de intensidad en bins de 1 Da para picos y pérdidas, más el precursor y aducto observados. Las dos aprenden de las mismas consultas de ajuste en las que la ventana contiene la respuesta y al menos un negativo después de excluir esqueletos del panel. La primera usa BCE sobre 512 bits Morgan de radio 2. La segunda usa entropía cruzada sobre las puntuaciones de los candidatos en la ventana. Las dos puntúan sumando los logits asociados a los bits activos del candidato. La distancia al precursor sirve como control.

Cada molécula tiene el mismo peso en MRR@25. Una identidad ausente de la ventana obtiene cero. El desempate usa el orden lexicográfico de la clave canónica. El remuestreo conserva esqueletos completos. El piloto estima el rendimiento de características espectrales simples en este panel y catálogo. La clasificación privada de Kaggle y las moléculas ausentes de todos los catálogos quedan fuera de la evaluación.

## Resultados

El catálogo reúne 276.940 estructuras. Cada brazo se ajustó durante ocho épocas con cada una de tres semillas sobre 9.799 ventanas. El panel tiene 250 moléculas, 184 esqueletos y 642 espectros. Las dos ventanas recuperaron las 250 identidades antes de puntuar.

| Brazo | MRR@25 · 10 ppm | Top 1 · 10 ppm | Recall@25 · 10 ppm | MRR@25 · 20 ppm |
| --- | ---: | ---: | ---: | ---: |
| Distancia de masa | 0,38163 | 51/250 | 225/250 | 0,38163 |
| Huella BCE | 0,28160 | 37/250 | 197/250 | 0,23817 |
| Recuperación contrastiva | 0,39002 | 58/250 | 224/250 | 0,33480 |

A 10 ppm la pérdida contrastiva mejoró +0,10842 de MRR@25 frente a BCE, con IC95% por esqueleto [0,06145; 0,15808] y ventaja en las tres semillas. Corrigió 35 primeras posiciones y perdió 14. Frente a distancia de masa, la diferencia fue +0,00839, con IC95% [−0,04375; 0,05599]. A 20 ppm conservó la ventaja sobre BCE (+0,09663) y quedó por debajo del control de masa (−0,04683).

## Reproducción en PowerShell

```powershell
$repo = 'C:/Users/MSI/Documents/Codex/Proyectos/casmi26-molecule-id'
$casmiPython = "$repo/.venv/Scripts/python.exe"
$train = "$repo/data/train.parquet"
& $casmiPython -B exp02/prepare_catalogue.py $train exp02/catalogue.csv
& $casmiPython -B exp02/compare_heads.py $train exp02/catalogue.csv exp02
```

`metrics.json` contiene las métricas por ventana y `ranks.csv` conserva el rango por consulta para los tres brazos. El rango 0 indica ausencia en la ventana. Los pesos de ambas redes se guardan en `heads.pt`.

Si el experimento 1 ha generado el universo de candidatos LOTUS, se pueden puntuar esas mismas filas con ambas redes. El fichero conserva las columnas `query_raw_key` y `source_smiles` y añade `bce` y `contrastive`. Los valores nulos indican que faltaba un espectro utilizable o una estructura legible.

```powershell
& $casmiPython -B exp02/score_lotus.py $train exp02/heads.pt exp01/results/lotus_candidates.parquet exp02/lotus_scores.parquet
```

`lotus_scores.parquet` conserva las 7.919 filas del manifiesto para 224 consultas con candidatos. `ice_scores.parquet` conserva las 12.562 filas del catálogo ICE para 200 consultas con candidatos. Ambas cabezas dieron puntuaciones finitas en todas esas filas. Los logits pueden ser negativos y se ordenan de mayor a menor.
