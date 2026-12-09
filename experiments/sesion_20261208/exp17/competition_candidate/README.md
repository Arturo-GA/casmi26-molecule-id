# Candidato offline .531 + MIST e ISDB

El notebook conserva las 41 celdas de sanpier v1 y añade una celda. Se basa en la regla congelada de Exp11. Un líder único, positivo y deduplicado de ISDB debe coincidir por conectividad con el líder único de MIST en la unión completa de candidatos compatibles con la fórmula. ISDB combina las vistas positiva y negativa como el buscador histórico. La fórmula se obtiene del acuerdo entre las dos ventanas históricas dentro de la tolerancia de precursor. El voto de MIST se calcula a partir de los MS² protonados del mismo rerun. [Regla congelada](../../exp11/PROTOCOL_retrieval.md)

Se promueve la conectividad al primer puesto considerando toda la lista y conservando el orden relativo de las demás. Si la conectividad ya figura en la lista, se conserva su SMILES de la base. Si está ausente, se usa el SMILES del acuerdo y se recorta a 25. Cuando el líder de ISDB ya es primero en la base, se omiten la ventana histórica completa y MIST, porque incluso un acuerdo deja la lista intacta. El proceso exige el hash de la salida v1 registrado en su prueba V66AG y escribe de forma atómica solo si termina la comprobación de la salida.

## Insumos y procedencia

- `jarturo/casmi26-isdb-lotus-v5-index` aloja ambas polaridades de ISDB v5. La celda verifica el archivo y los diez miembros utilizados. [Fuente ISDB y licencia CC BY 4.0](https://doi.org/10.5281/zenodo.14887271)
- `jarturo/casmi26-exp14-mist-msg-aug` contiene el checkpoint EMA público MSG-aug, una copia mínima de los módulos de inferencia y un wheel Linux de h5py. Los pesos y los veinte miembros se verifican individualmente. [Checkpoint y licencia MIT](https://doi.org/10.5281/zenodo.23303289)
- `jarturo/casmi26-parent-sim` aporta las cinco matrices y el diccionario de espectros históricos ICEBERG. La celda verifica los cinco hashes y usa el banco para construir la fórmula y la unión MIST. La auditoría anterior no pudo certificar los pesos usados en los ocho tramos RunPod. Esta limitación de procedencia sigue abierta para decidir elegibilidad de envío. [Auditoría del banco histórico](../../exp01/competition_candidate/AUDITORIA.md)

El notebook nuevo agrega esas tres fuentes a las directamente heredadas de v1. Instala RDKit 2026.03.3 y h5py 3.16.0 con wheels locales para CPython 3.13, sin resolver dependencias ni usar Internet. El tiempo máximo adicional es 900 s desde que comienza la celda. Cuando falla el adaptador en scoring, registra `fallback_to_v1` en `exp17_consensus_receipt.json` y conserva la salida base.

## Comprobaciones locales

La rama de commit selecciona hasta doce consultas visibles con [M+H]+, usa los archivos montados y ejecuta ISDB, la ventana histórica y MIST. Deja el CSV base intacto. El ensayo de la celda construida ejecutó la inferencia real en RTX para once consultas visibles y codificó veinte espectros de ocho consultas. Produjo dos acuerdos en 24,7 s de inferencia y conservó los bytes del CSV. En Windows se simuló la instalación de los wheels del notebook y el runtime ejecutó con las versiones locales fijadas. El commit y el rerun de Kaggle T4 quedan por validar. [Recibo de smoke](checks/commit_smoke.json)

`verify_retrieval.py` obtuvo cinco cambios en Rypar y siete en CIeaD frente a .531. Los cambios respectivos fueron +0,02907 y +0,00655 de MRR@25, con dos líderes netos adicionales en cada panel. En CIeaD, el intervalo bootstrap pareado del 95 % incluye cero. Entre las 115 identidades de CIeaD ausentes del inventario sintético público de MIST, hubo un líder ganado y ninguno perdido, con +0,00435 de MRR@25. Rypar no mejoró en sus 26 identidades ausentes de ese inventario. El inventario es una comprobación de exposición parcial al entrenamiento. [Rypar](../../exp11/results/retrieval/msg-aug/rypar_agreement_scores.json) · [CIeaD](../../exp11/results/retrieval/msg-aug/ciead_agreement_scores.json) · [Sensibilidad por inventario](checks/synthetic_sensitivity.json)

| Panel | Consultas | Acuerdos reproducidos byte a byte | Promociones reproducidas | Ventanas completas y optimizadas |
|---|---:|---:|---:|---:|
| Rypar | 43 | 8 | 5 | 36 → 31 |
| CIeaD | 200 | 24 | 7 | 144 → 114 |
| Myco | 51 | 8 | 2 | 41 → 33 |

Los CSV de las 43, 200 y 51 listas reproducen byte a byte las reconstrucciones independientes. El modo completo y el optimizado coinciden en cada panel. El optimizado tardó 162,8 s en Rypar, 201,5 s en CIeaD y 63,6 s en Myco en la máquina local. [Paridad Rypar](checks/rypar_two_parity.json) · [Paridad CIeaD](checks/ciead_two_parity.json) · [Paridad Myco](checks/myco_two_parity.json)

`build.py` genera el notebook y fija los hashes. `check_commit_smoke.py` ejecuta la prueba local de la celda añadida. `check_parity.py PANEL` compara las salidas locales con los acuerdos congelados y comprueba byte por byte el CSV de listas del modo optimizado frente a la regla completa en los paneles con replay .531. Los datos y los resultados de las pruebas se quedan en `checks/`.
