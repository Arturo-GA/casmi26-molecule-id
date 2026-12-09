# Exp03. Recuperación de conjugados por MS/MS

## Pregunta

¿La combinación de dos subestructuras respaldadas por espectros experimentales y de fragmentos que conservan el enlace recupera candidatos adicionales en el panel NP ciego? La unidad de evaluación es la molécula. El recuperador usa exclusivamente el parquet ciego y el train oficial de CASMI. La evaluación por identidad ocurre tras congelar los candidatos y sus hashes.

El punto de partida es la búsqueda espectral reversa más la diferencia de masa de Xing y colaboradores. Su evidencia se interpreta a nivel de subestructura. El ensayo anterior de adición de aminoácidos ordenó por el coseno del padre: generó la respuesta en 11/16 conjugados biliares de interés al relajar la compuerta, en 4/16 con la compuerta y disparó en 55/424 controles sin conjugado aminoacídico. Sus estratos históricos motivan la prueba y quedan fuera del ajuste de umbrales. [Método de Xing y colaboradores](https://github.com/Philipbear/conjugated_metabolome) · [Ensayo previo](https://github.com/Arturo-GA/casmi26-molecule-id/tree/main/experiments/claude_conjugados_aa_20261106)

## Búsqueda

1. Se cubren O-hexósidos por unión de un alcohol o fenol a una hexopiranosa, amidas de ácidos carboxílicos con aminoácidos primarios y ésteres de ácidos carboxílicos con un inventario cerrado de alcoholes. La transformación pierde H₂O. El inventario de B se versiona con el código. Cada estructura genera solo enlaces compatibles con sus grupos funcionales. En el caso de las hexosas se enumeran los dos anómeros de glucosa, galactosa y manosa. [Glucosa](https://pubchem.ncbi.nlm.nih.gov/compound/64689) · [Galactosa](https://pubchem.ncbi.nlm.nih.gov/compound/439353)
2. Se parte de la masa neutra vista por vista usando aductos explícitos. Se indexa A por masa y B por primera parte del InChIKey en el train oficial. Se eliminan las identidades bajo la máscara global si existe. La ventana final es de 10 ppm. Se seleccionan filas de train por masa aproximada del precursor y fórmula antes de convertir sus picos y antes de usar RDKit en A.
3. En una misma vista, A necesita dos fragmentos directos y coseno reverso ≥0,45. B necesita al menos un fragmento experimental distinto de los atribuidos a A y coseno reverso ≥0,45. Un segundo fragmento de B o una pérdida observada que da la masa protonada/deprotonada de A corrobora esa señal. Se ignoran picos del precursor, picos de intensidad relativa menor de 0,003 y picos menores de 55 Da. Se usan hasta 32 fragmentos del espectro de referencia y 64 de consulta, tolerancia absoluta de 0,01 Da. Los dos componentes deben aportar evidencia en la misma polaridad.
4. Se generan productos para los 16 pares mejor puntuados de cada vista y brazo que cruzan las compuertas. Los padres pasan a RDKit tras esa poda y se admiten estructuras neutras de hasta 70 átomos pesados. Se comprueba valencia, masa y unicidad por SMILES canónico isomérico. Se exige un pico residual compatible con fragmentación de uno o dos enlaces que retenga los dos extremos del enlace nuevo. El pico debe quedar fuera de las coincidencias experimentales de A y B y de los fragmentos calculados de las partes libres. Se excluyen las pérdidas genéricas de agua, amoníaco, CO y CO₂ del producto intacto. El cálculo admite el portador de carga del aducto o la protonación/deprotonación y desplazamientos de hidrógeno de −1, 0 y +1.
5. El score suma el coseno reverso de A, el de B y la fracción de intensidad transformada de picos residuales. Se mantiene el mejor apoyo en una vista por producto. Los empates conservan el mismo rango. Un sitio de unión queda sin resolver si se enumeran alternativas con apoyo comparable. El método informa hipótesis explícitas y su ambigüedad. Los espectros de referencias se agrupan por conectividad, por lo que el puntaje carece de atribución estereoquímica.

## Control y auditoría

El brazo `dual` usa el espectro real de B. El brazo `shuffled_b` reemplaza sus picos por los de otro B de la misma familia funcional y polaridad, con preferencia por una masa similar. La estructura de B, sus hipótesis de enlace, la ventana de masa y el resto del algoritmo se conservan. El emparejamiento de masa adopta brazos pareados cuando hay espectros para ambos B. Las consultas sin reemplazo disponible contribuyen a la cobertura de `dual` y se identifican en la auditoría.

Por consulta se conservan el número de pares por masa, el número con referencia B, los pares que pasan A, los que pasan A+B, los productos con enlace válido y los que pasan el requisito residual. Los recuentos suman oportunidades por vista antes de deduplicar estructuras a nivel de molécula. Las abstenciones incluyen la etapa alcanzada. Se informan cobertura, top-1, top-25, MRR, cuántos aciertos quedan empatados y cuántos candidatos aparecen en controles no conjugados si el manifiesto permite distinguirlos. Los brazos se reportan como señales independientes del baseline. El script tampoco necesita su ranking.

## Ejecución

```powershell
python exp03/smoke.py
python exp03/retrieve.py --train <train.parquet> --queries independent=<queries.parquet> --out-dir exp03/runs
python exp03/retrieve.py --train <train.parquet> --queries mechanism=exp03/mechanism/blind.parquet --mask-keys exp03/mechanism/mask.txt --out-dir exp03/runs
```

`--queries` puede repetirse para compartir una pasada por train. `--mask-keys` aplica a toda esa ejecución y admite una clave InChIKey completa o de 14 caracteres por línea. `predictions.jsonl` conserva todos los candidatos y sus picos de apoyo. `candidates.csv` conserva las hipótesis con rango ≤25, incluidos empates en el límite. `summary.json` registra el banco B, decisiones del control, recuentos y hashes.
