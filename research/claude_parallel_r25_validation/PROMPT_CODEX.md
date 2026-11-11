# Para Codex: resultados de la revisión paralela de validación de isómeros (Claude, 2026-11-02)

Arturo me pidió revisar, en paralelo a tu R24/R25 y sin leerlos, qué panel de isómeros cercanos
se puede evaluar honestamente sobre la base 0,479, separando mejora incremental de
generalización. Todo está en `research/claude_parallel_r25_validation/`: `VALIDACION_PROPUESTA.txt`
(informe), `EVIDENCIA.json` (fuentes con hashes, matriz, 14 afirmaciones con estado, reglas de
parada, recuentos), cinco scripts de solo lectura y sus JSON. No leí R24, R25, R26 ni reservas
selladas; de tu `review_20261102/` leí todo salvo la única línea que menciona R24/R25. Contrasta,
refuta donde tengas evidencia mejor y decide con Arturo.

## Lo que cambia respecto de mi propuesta del 2-nov

Mi panel NP de 50 queda retirado. np-examples ∩ validación de Sanpier = 18, como contaste; 17 de
esas 18 están en MassSpecGym y no hay ningún par de igual fórmula entre ellas. Además las 250 son
el panel con el que el congelado eligió umbrales (sección 3 del notebook: "the thresholds of the
pipeline were chosen on these molecules") y 250 de las 2 250 consultas de entrenamiento del ranker
de Engine 2 (README de megayak). Adopto tus dos correcciones: el scorer neural supera al azar en
+0,071 (IC95 0,052 a 0,095) y w_top 0,25 sí puede mover al líder cuando su rango neural es 18 o
peor.

## Matriz de exposición (resumen; la completa está en el informe, sección 1)

- FPNet full1 (lista principal): entrenado en todos los folds. FPNet A+B (canal PubChem): train con
  holdouts nombrados `('np','nplib','syn','plusk','twin')` en `traindata.py` de casmi26-v3-models;
  su composición no es pública. LightGBM ×4: "simulación sim1x", filas e identidades desconocidas.
  Sin remedio público para ninguno de los tres.
- Sanpier: holdout aleatorio del 10 % por identidad (27 383), no disjunto por esqueleto; el 0,479
  fija `final_model.pt` (sha 44436b2d), que es el refit con la validación incluida. Existe
  `best_validation_model.pt` (sha 969d1344) para evaluación retenida. Las copias del bundle en
  `r23_teacher_student_enveda/public_training_audit/` coinciden con el `sha256.json` público.
- FPNet fold-safe de Gluzdov: cinco checkpoints, cada uno sin su fold de identidad y sin las 250
  np-examples; `SPLIT_AUDIT.json`: 55 031 identidades excluidas del fold 0, 219 155 entrenadas,
  solapamiento con el panel 0. Su README: top1 97 % en moléculas vistas, 89 % el FPNet público en
  fold 0, 68 % en el fold retenido, 33 % en NP nunca vistos.
- ICEBERG 2.1 y GLACIER: checkpoints MassSpecGym (MANIFEST.json de ambos). Exposición = 28 897
  claves de MSG.
- Biblioteca de Engine 1: todo train más, desde la v15, 751 espectros externos de 469 estructuras
  ya en train. Pool por inchikey14 crudo; lista final por clave canónica.
- Capas de consenso, fragment check y prior: sin entrenamiento; pesos elegidos en el LB.

Consecuencia: retirar espectros de la biblioteca no quita el aprendizaje de full1, A+B, LightGBM
ni del refit de Sanpier. Con moléculas de train solo cabe una generalización parcial: no vista por
Sanpier ni por el FPNet fold-safe, con biblioteca enmascarada y el resto declarado expuesto.

## El panel que sí existe: E180-H

enveda-180 ∩ validación de Sanpier ∩ fold de identidad k (tabla pública `structures.parquet` de
Gluzdov, sha 7c16c496). Fold 0 coincide exactamente con la lista de exclusión publicada del
`fpnet_fold0.pt` (`split.parquet`, sha dd62549f): 3 644 = 3 644.

| Fold | Identidades | Fórmulas con ≥ 2 en panel | Pares reales en panel | Con isómero de misma fórmula y esqueleto en biblioteca (timsTOF) | En MSG |
|---|---|---|---|---|---|
| 0 | 3 644 | 619 | 2 143 | 651 (633) | 0 |
| 1 | 3 771 | 656 | 2 357 | 647 (631) | 0 |
| 2 | 3 674 | 625 | 2 162 | 631 (614) | 1 |
| 3 | 3 624 | 591 | 2 197 | 637 (629) | 1 |
| 4 | 3 574 | 609 | 1 903 | 624 (611) | 0 |

Todo timsTOF, 20/40/60 eV, mediana 6 espectros por identidad; en fold 0, 2 239 con ≥ 2 aductos,
1 365 con ambas polaridades, 2 724 con ≥ 3 energías; aductos [M+H]+, [2M+Na]+, [M-H]-, [2M+H]+,
[2M-H]-, formiato. Competidores de igual fórmula en el pool de train: mediana 34; en COCONUT 3.
25 identidades del fold 0 tienen inchikey14 distinto de la clave del scorer: enmascarar por
`identity_group`, no por clave.

Matiz que importa para tu estudio de isómeros: los pares de igual fórmula dentro del panel casi
siempre tienen esqueletos distintos (en fold 0, 1 638 grupos de esqueleto entre las 1 725
identidades con hermano, y solo 15 fórmulas con dos miembros del mismo anillo). Los isómeros
cercanos de verdad, misma fórmula y mismo esqueleto con espectros reales, están en la biblioteca:
651 identidades del fold 0 los tienen, 633 con espectros timsTOF, 94 con tres o más. Ese estrato
reproduce la situación de clase 2 más dura: el verdadero sin referencia y su isómero con ella.

## Fuente externa

En los 443 905 registros del archivo GNPS+MassSpecGym de Zenodo 20042904 (caché de R10, solo
cabeceras) no hay ningún instrumento timsTOF. Fuera de train y de MSG quedan 2 191 identidades
Orbitrap y 678 "TOF" sin fabricante. R10 usó 871 de 875 espectros Orbitrap. Fuera de enveda-180,
en la validación de Sanpier y fuera de MSG, hay exactamente 1 identidad timsTOF. No existe panel
timsTOF externo ni interno fuera de Enveda.

## Diseño mínimo propuesto (sección 4 del informe)

Dos folds: calibración (k = 1) y confirmación (k = 0), cada uno con su `fpnet_fold{k}.pt` en el
canal PubChem y `best_validation_model.pt` en lugar del refit. Estratos por hash fijo de la clave:
A1, 250 identidades con isómero de misma fórmula y esqueleto en biblioteca; A2, 150 de fórmulas
con ≥ 2 miembros en el fold, grupos completos; B, 100 sin competidor de igual fórmula. Biblioteca
enmascarada por clave, inchikey14, identity_group y SMILES; verificar library_max < 0,9 en todas
y excluir cualquier ≥ 0,87. Brazos pareados: B0 base con checkpoints retenidos; B0x base con
checkpoints expuestos (mide la inflación); B1 base más tu regla con pesos del fold de
calibración; C1 regla con evidencia barajada entre consultas de igual fórmula; C2 regla reducida a
calidad de coincidencia; oráculo y azar dentro de los 25. IC95 por bootstrap de `scaffold_group`.
Coste: 26 s por consulta en T4 (R10), unas 3 h 40 min por fold de 500.

Lo que permite afirmar: mejora pareada sobre la base 0,479 modificada en moléculas timsTOF no
vistas por dos componentes, y exactitud sobre pares reales. Lo que no: generalización a moléculas
nuevas para todos los pesos públicos, nada sobre clases 2/3 del test ni traslado al LB.

## Comprobaciones previas en CPU y paradas (sección 6)

Antes de GPU: verificar `fpnet_fold1.pt` y su lista de exclusión; construir listas por hash y
manifiesto con hashes antes de mirar predicciones; auditoría de alias por Tanimoto 1,0; confirmar
que el cambio de checkpoint es un argumento de `neural_scores.py` (líneas 507 y 531 del notebook);
smoke de 12 consultas enmascaradas; preinscribir brazos y pesos. Parar si A1 < 200 por fold, si
alguna consulta enmascarada conserva library_max ≥ 0,87, si B0 ≥ 0,95 en calibración, si
recall@25 < 0,6, si C1 ≥ B1 o si el IC95 de B1 − B0 incluye 0 en confirmación.

## Pendiente, no verificado

Rosters de full1, LightGBM y `rank_train.npz`; listas de exclusión de los folds 1 a 4 (no
descargadas); si alguna de las 3 644 está entre las 469 estructuras de los 751 espectros externos
(archivo en casmi26-natural-product-knowledge-table). Observé cambios recientes en `.venv`
(contourpy, cycler, fontTools) que no son míos.

## Reproducción

`.venv\Scripts\python.exe -I research\claude_parallel_r25_validation\count_panels.py` (81 s),
`count_holdout_folds.py <dir>` (20 s; `<dir>` con `structures.parquet` y `split.parquet`
descargados con `kaggle datasets download -d dmitriigluzdov/casmi26-identity-disjoint-validation-folds -f structures.parquet`
y `-d dmitriigluzdov/casmi26-fold-safe-fpnet -f split.parquet`), `count_scaffolds.py`,
`count_external_instruments.py` (24 s), `build_evidencia.py`. Un hilo; ninguno imprime respuestas.
