# Exp06. Cobertura de bibliotecas experimentales externas

La pregunta es si una biblioteca pública aporta espectros de referencia independientes de las 243 consultas Rypar y CIeaD congeladas y de los recursos ya usados por la base. El censo acepta coincidencia por la clave oficial de CASMI 2026, calculada con RDKit 2026.03.3. La composición de átomos pesados solo sirve para reducir las estructuras a canonicalizar. Para una coincidencia potencial se requiere MS² experimental, aducto utilizable y compartido con una vista original, procedencia atribuible a otra adquisición y licencia del registro original. Se dejan fuera espectros simulados, propagados, de fuente indeterminada o duplicados de la consulta, el entrenamiento oficial o el banco auxiliar. El formato público de un agregado no resuelve la licencia ni la independencia de cada adquisición.

## MoNA oficial

El índice público de descargas `rest/downloads/predefined` fija la etiqueta, el identificador y el tamaño de cada exportación. Se descargaron los ZIP JSON para mantener los metadatos de MoNA. La lectura recorre todos los registros del archivo y conserva su SHA-256. El censo de Vaniya/Fiehn Natural Products Library, MetaboBASE, HCD Natural Products y Agilent QTOF LC-MS/MS abarcó 73.098 registros, con cero coincidencias canónicas en las 243 identidades. El recuento de espectros incluye el posible solapamiento entre esas exportaciones, y no es un recuento de espectros únicos. [Exportaciones MoNA](https://mona.fiehnlab.ucdavis.edu/downloads), [licencia MoNA](https://mona.fiehnlab.ucdavis.edu/documentation/license), [censo](results/mona_core.json), [manifiesto del índice](data/mona_sources.json).

Los otros dos archivos, BEH C18 positivo y negativo, contienen 4.360 registros. El censo MoNA completo de estas seis exportaciones cubre 77.458 registros y encuentra ocho espectros de tres identidades de CIeaD, todos de BEH C18. Cinco espectros MS² coinciden con un aducto observado en las consultas. Ninguno reproduce el perfil completo de su consulta ni el de los espectros oficiales inspeccionados en la franja de ±0,02 Da. La prueba de duplicados usa el mismo número de picos positivos, m/z ordenado con tolerancia de 0,001 Da e intensidades normalizadas al máximo con tolerancia absoluta de 0,002. El resultado atañe a perfiles completos y no descarta una misma adquisición que haya sido recortada o reprocesada.

| Clave CASMI | Identidad | Mejor acceso compatible por error de precursor | Error frente a la consulta |
|---|---|---|---:|
| `RQJDUEKERVZLLU` | 4-Hidroxibencilamina | `2001826` `[M+H]+` | +1,21 ppm |
| `RRVWIPPRKMQDAO` | Colutehidroquinona | `2001076` `[M+H]+` | +0,26 ppm |
| `KKPOCTPNZPXINH` | Deoxishikonina | `2000737` `[M+H]+` | −3,73 ppm |

El registro negativo `1001495` de colutehidroquinona está a −11,64 ppm frente a CIeaD. Los cuatro registros protonados compatibles están dentro de 10 ppm. El acceso `2001826` contiene cinco picos en total. La procedencia publicada de los accesos BEH se limita a un kit comercial y un depositante de UC Davis. La ficha no enlaza cada espectro con la adquisición ni con un estudio concreto. LibGen describe adquisiciones de estándares del mismo laboratorio en columna Waters BEH C18, pero esa publicación no identifica los cinco accesos. Por tanto, 3/243 es cobertura nueva por clave exacta en el censo, con 0/243 referencias de independencia verificable según el criterio establecido. No se puntuó un nuevo buscador ni se cambiaron predicciones de 0,531. [Censo MoNA](results/mona_bulk.json), [auditoría de perfiles](results/adjudication_bulk.json), [LibGen](https://doi.org/10.1021/acs.analchem.3c02263).

## FragHub

El miembro LC negativo experimental del ZIP de salida de FragHub v1.3.1 se leyó completo por rangos HTTP y pasó la comprobación CRC32 del ZIP. Se inspeccionaron 757.172 registros. Las estructuras que pudieron leerse no produjeron coincidencias por clave en las 243 consultas. Los miembros explícitos in silico quedaron fuera. [FragHub v1.3.1](https://doi.org/10.5281/zenodo.15421997), [censo negativo](results/fraghub_neg.json).

El miembro LC positivo también pasó el CRC32. Se inspeccionaron 2.389.040 registros, incluidos 877 sin estructura utilizable. Tres registros etiquetados como experimentales cubrieron dos claves que ya estaban en el censo de MoNA. Dos tienen aducto compatible. `MoNA_0003054` y `Alkaloids000556` reproducen los perfiles completos de los accesos MoNA `2000340` y `2001826`, con el mismo precursor. El tercer registro corresponde a un aducto de sodio ausente para esa consulta. FragHub no añade una clave ni una adquisición compatible verificable. La unión de ambas auditorías queda en 3/243 por estructura y 0/243 con independencia documentada. [Censo positivo](results/fraghub_pos.json), [auditoría de perfiles](results/adjudication_fraghub.json).

## Antecedentes de CASMI

El experimento E01 del repositorio principal ya midió la transferencia de biblioteca mediante consultas mona+msdial contenidas en el entrenamiento oficial, retirando el origen o la identidad según C1 y C2. El trabajo R78 comparó las listas de V589 antes y después de ExtLib y verificó referencias Hata y MassBank con un subconjunto retirado del recuperador. R66 documentó la necesidad de controlar licencia y duplicados, y el piloto fue cancelado. La validación de Exp06 reutiliza el principio de biblioteca independiente con otra cohorte y nuevos insumos públicos. No constituye una arquitectura nueva de búsqueda espectral. [E01](https://github.com/Arturo-GA/casmi26-molecule-id/tree/main/experiments/b0_e01_panels), [R78](https://github.com/Arturo-GA/casmi26-molecule-id/tree/main/experiments/r78_v589_fresh_confirmation), [R66](https://github.com/Arturo-GA/casmi26-molecule-id/tree/main/research/r66_blind_elimination).

## Reproducción

La lectura del ZIP experimental de FragHub consulta sólo el miembro LC de cada polaridad. Las exportaciones oficiales de MoNA se identifican por URL, fecha y tamaño en `data/mona_sources.json`. Las salidas del censo contienen claves verdaderas y accesos coincidentes, por lo que quedan fuera de cualquier entrada de búsqueda ciega.

```powershell
$inputs = (Get-Content exp06/data/mona_sources.json -Raw | ConvertFrom-Json) | ForEach-Object { Join-Path exp06/data $_.file }
python exp06/coverage.py --output exp06/results/mona_bulk.json --mona @inputs
python exp06/coverage.py --fraghub NEG --output exp06/results/fraghub_neg.json
python exp06/coverage.py --fraghub POS --output exp06/results/fraghub_pos.json
python exp06/verify_hits.py --output exp06/results/adjudication_bulk.json exp06/results/mona_bulk.json
python exp06/verify_hits.py --output exp06/results/adjudication_fraghub.json exp06/results/fraghub_pos.json
```
