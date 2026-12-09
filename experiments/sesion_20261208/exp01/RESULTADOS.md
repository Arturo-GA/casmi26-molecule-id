# ¿Recuperan ISDB‑LOTUS e ICEBERG estructuras que pierde la base?

La búsqueda directa funcionó como identificador de algunos compuestos. En la confirmación histórica R10, ninguna de las 133 estructuras ausentes de la lista original entró en las ventanas consultables de estos dos bancos. En Enveda NP, ampliar la búsqueda frente a las 25 candidatas del FPNet público dejó nueve respuestas correctas fuera del top 25. El único rescate al integrar ISDB se produjo en un ensayo antiguo que había retirado la identidad correcta de la base.

## Búsqueda en productos naturales

Se puntuó el espectro de cada candidata compatible a ±10 ppm de la masa neutra observada. En cada comparación se mantuvieron consultas, banco, aductos, métrica de conectividad y puntuador espectral. MRR@25 asigna cero cuando la respuesta no está entre las primeras 25. [Protocolo](protocol.md)

| Enveda NP, 250 consultas | Respuesta en el universo | Top 1 | Top 25 | MRR@25 |
|---|---:|---:|---:|---:|
| ISDB, ventana completa | 158 | 66 | 147 | 0,35044 |
| ISDB, primeras 25 por FPNet público | 157 | 66 | 156 | 0,35967 |
| ISDB, primeras 60 por FPNet público | 157 | 66 | 149 | 0,35137 |
| ICEBERG, ventana completa | 0 | 0 | 0 | 0 |
| Fusión de rangos ISDB e ICEBERG | 158 | 16 | 130 | 0,13944 |

De las 250 consultas, 87 tenían más de 25 candidatas ISDB. Quitar el filtro de 25 empeoró el rango recíproco de 34 consultas y mejoró cero. Diferencia media −0,00923 con IC95 % pareado [−0,01354, −0,00552]. La selección se hizo dentro de las propias candidatas ISDB con el checkpoint Full1 publicado. Este corte diagnóstico no reproduce toda la selección de la versión 0,531. Full1 pudo ver el panel durante el entrenamiento. El banco ICEBERG se construyó excluyendo estructuras de entrenamiento, lo que impide juzgar aquí su capacidad para identificar estructuras nuevas. [Comparación por corte](results/np_lotus_vs_fpnet_fz.json) · [Resultados por fuente](results/np_metrics.json)

## Cambios sobre listas reales

Los dos primeros cambios se fijaron antes de puntuar LOTUS. El acuerdo promueve al primer puesto la misma primera conectividad predicha por ambos simuladores. La inserción individual protege al líder y exige coseno ≥0,70 y ventaja ≥0,10 sobre la segunda estructura. La variante ICEBERG se añadió de forma exploratoria tras ver sus aciertos aislados en R10 y antes de comparar sus mejoras con la base.

| Panel y versión de la base | Consultas | MRR original | Δ acuerdo a 1 | Δ ISDB a 2 |
|---|---:|---:|---:|---:|
| R10 confirmación, MIDX 0,479 | 384 | 0,42149 | −0,01441 | 0 |
| R61, referencias exactas enmascaradas, versión 0,480 | 96 | 0,97656 | −0,03125 | 0 |
| R78, V589 | 40 | 0,42917 | −0,01250 | +0,01250 |
| Muestra visible que sí procesó el notebook 0,531 | 12 | 0,06115 | 0 | 0 |

En R10 confirmación el acuerdo perjudicó a 18 consultas, desbancó diez respuestas correctas del primer lugar y mejoró cero. IC95 % del ΔMRR [−0,02303, −0,00727]. De los 133 fallos de cobertura de la base, cero tenían la respuesta en los bancos, aductos y ventanas empleados. La inserción selectiva de ICEBERG tampoco cambió el MRR. Sobre las 512 de ambos splits, ICEBERG por sí solo dio 46 primeros puestos. La base ya situaba las 46 estructuras entre la primera y quinta posición. En el subgrupo de 96 elegido previamente por ausencia en las tres bibliotecas externas y por hash, fueron 18 aciertos ICEBERG, 16 de ellos ya primeros en la base. De esas 96 consultas, 94 procedían de ReFRAME, lo que limita la transferencia a productos naturales. [R10 por partición](results/r10_by_split.json) · [Listas y procedencia](../baseline/README.md)

De los 133 fallos de confirmación R10, 116 tenían espectros procedentes de Multiplex Synthesis. Solo 102 de los 133 ofrecían al menos un espectro interpretable en los dos aductos admitidos por el buscador. Ninguna de esas 102 respuestas entró en las ventanas consultables. Este panel permite juzgar esos fallos históricos. Su composición deja abierta la cobertura de los productos naturales del concurso.

En R61 se conservaron las candidatas al retirar sus referencias directas. Promover el acuerdo hizo pasar seis aciertos del puesto 1 al 2. En R78 el único rescate de ISDB fue la consulta natural SPJFYYJXNPEZDW, cuyo compuesto se había retirado deliberadamente de la recuperación directa. El acuerdo a primer puesto perjudicó una consulta natural sin máscara. En el notebook 0,531 publicado solo hay predicciones reales en 12 filas de la muestra visible. Las dos reglas mantuvieron el MRR en esas 12. La prueba carece de potencia para estimar un cambio en la clasificación privada. [R61](results/r61_masked0480_comparison.json) · [R78](results/r78_v589_comparison.json) · [Muestra 0,531](results/smoke_0531_comparison.json)

## Controles externos

De 3.130 identidades anotadas en NIHNP, nueve quedaron fuera del entrenamiento según la conectividad canónica de la métrica. Seis tenían espectro MS2 y aducto utilizables. ISDB obtuvo tres primeros lugares sobre las nueve. En Tübingen quedaron siete de 322, cuatro utilizables e ISDB obtuvo un primer lugar sobre las siete. En TargetMolHTSNP, las 1.420 conectividades detectadas ya figuraban en entrenamiento. Las etiquetas externas aportan escasa evidencia independiente sobre productos naturales nuevos. [NIHNP](../external/NIHNP.md) · [Tübingen](../external/TUEBINGEN.md) · [TargetMol](../external/TARGETMOL.md)

## Reproducción

Los índices locales contienen 149.176 registros ISDB positivos, 148.908 negativos y 354.938 consensos ICEBERG en modo positivo. Las descargas ISDB se comprobaron contra el MD5 publicado para cada MGF y los archivos ICEBERG contra el SHA‑256 del manifiesto. Las puntuaciones y los rangos individuales están en `results/`. El entorno utilizado es la venv del repositorio CASMI. [ISDB‑LOTUS v5](https://zenodo.org/records/14887271) · [Datos de origen R10](https://zenodo.org/records/20042904)

```powershell
$casmiPython = 'C:/Users/MSI/Documents/Codex/Proyectos/casmi26-molecule-id/.venv/Scripts/python.exe'
& $casmiPython exp01/retrieve.py --source lotus
& $casmiPython exp01/retrieve.py --source ice
& $casmiPython exp01/evaluate.py --panel np
& $casmiPython exp01/compare_windows.py baseline/lotus_fpnet.parquet --feature fpnet_fz
& $casmiPython exp01/reference_panels.py --r10
& $casmiPython exp01/retrieve.py --panel r10 --external exp01/data/r10.jsonl --source lotus
& $casmiPython exp01/retrieve.py --panel r10 --external exp01/data/r10.jsonl --source ice
& $casmiPython exp01/evaluate.py --panel r10
& $casmiPython exp01/replay_comparison.py --panel r10 --shortlist baseline/historical_r10_outputs/r10_midx0479_shortlist.csv --label r10_midx0479 --explore-ice
& $casmiPython exp01/r10_summary.py
```
