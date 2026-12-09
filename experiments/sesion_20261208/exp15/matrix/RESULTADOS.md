# Exp15. Propuestas de Exp16 con fragmentación negativa

El experimento compara todos los productos nuevos de la matriz compatibles con la fórmula inferida de .531 contra los candidatos nativos de esa misma fórmula. FIORA OS v1.0.0 se evalúa con el espectro medido y con pérdidas de otro espectro del panel. Una única estructura ganadora de la matriz desplaza exclusivamente el puesto 25, o se añade después del último candidato si la lista es más corta. [Protocolo congelado](PROTOCOL.md)

| Panel | Consultas | Con [M−H]− | Productos de matriz | Productos en consultas con [M−H]− |
|---|---:|---:|---:|---:|
| Rypar | 43 | 42 | 148 | 146 en 26 consultas |
| CIeaD | 200 | 122 | 250 | 159 en 30 consultas |
| Myco | 51 | 0 | 3 | 0 |

CIeaD tiene productos de Exp16 disponibles. Falta su CSV final .531 verificado para determinar competidores nativos. Myco queda fuera del experimento por ausencia de espectros [M−H]−. [Censo ciego de entrada](blind_incoming.json)

Rypar deja 120 productos y 595 candidatos nativos en 24 grupos después de aplicar la fórmula y deduplicar. La simulación requiere 447 corridas nuevas de estructura y energía. Se reutilizan los espectros teóricos disponibles de FIORA por SMILES exacto, aducto y energía, sin importar sus puntuaciones previas. [Entradas congeladas](rypar/frozen_input.json)

Los 24 grupos se puntuaron por completo. Las 447 simulaciones nuevas tardaron 32,2 s en CPU. El brazo real hizo 0 cambios, 0 rescates y 0 pérdidas. El control hizo 1 cambio, 0 rescates y 0 pérdidas. Ambos obtuvieron ΔMRR@25 de 0 en las 43 consultas y también al excluir el caso de isoacteósido según el control de calidad de fuente. Las propuestas de ambos brazos quedaron congeladas antes de cargar etiquetas. [Predicciones ciegas](rypar/predictions.json) · [Resultados](rypar/results.json)

La matriz generó 2 respuestas exactas en 43 consultas. Paucatalinone I fue la única ausente de .531 y entró al grupo por fórmula y por aducto. Su adquisición [M−H]− registró un precursor de 483,2024 y dejó un único fragmento utilizable a 303,1231. Ese pico quedó sin pareja dentro de 0,02 Da en las simulaciones de las 29 conectividades del grupo, que incluía cinco productos de la matriz. El brazo real empató a cero y se abstuvo. El ensayo demuestra el techo de generación en este caso y deja sin demostrar la selección por FIORA. [Diagnóstico del caso](rypar/miss_case_diagnostic.json)

Para repetir el análisis cuando llegue el CSV verificado de otro panel, ejecuta las operaciones `prepare`, `infer`, `rank` y `evaluate` de `python exp15/matrix/run.py PANEL OPERACIÓN`, en ese orden. Las tres primeras fases usan solo insumos ciegos y fijan sus hashes.

## Repetición Rypar a 40 y 60 eV

Se recuperaron 42 de 43 estándares a cada energía, exactamente los 42 con MS² HCD negativo en el panel original. Los 84 registros alternativos son del mismo Orbitrap IQ‑X serie FSN50175, de Tomas Rypar en BOKU. Se verificaron el InChIKey completo publicado, el aducto [M−H]−, la polaridad negativa y una masa de precursor compatible. El MGF registra `CHARGE: 0-` tanto en las adquisiciones originales como en las alternativas. La asignación de carga −1 proviene del aducto y de la comprobación de masa. Los 24 grupos pudieron puntuarse por completo a ambas energías. Reinyectar las adquisiciones originales en el repetidor reprodujo exactamente los scores y las propuestas. [Biblioteca experimental](https://doi.org/10.5281/zenodo.16762591) · [Protocolo de repetición](REPETICION_PROTOCOLO.md) · [Espectros y procedencia](replicates/acquisitions.json)

| HCD experimental | Picos utilizables para paucatalinone I | Rango real entre 29 | Rango real entre 5 productos de matriz | Coseno real | Mejor nativo |
|---|---:|---:|---:|---:|---:|
| Original | 1 | Empate 1–29 | Empate 1–5 | 0 | 0 |
| 40 eV | 72 | 6 | 3 | 0,01602 | 0,03351 |
| 60 eV | 64 | 10 | 4 | 0,00460 | 0,03134 |

Más fragmentos permitieron resolver el empate de paucatalinone I, que siguió por detrás de candidatos nativos a las dos energías. A 40 eV ambos brazos cambiaron 0 listas. A 60 eV el brazo real cambió 3 listas y el control 2. Los dos brazos, a ambas energías, dieron 0 rescates, 0 pérdidas y ΔMRR@25 de 0. La sensibilidad de fuente de 42 identidades dio los mismos recuentos. Los m/z de los picos utilizables, los rangos del control y los accesos concretos quedan en el recibo. [Predicciones ciegas](replicates/predictions.json) · [Recibo de resultados](replicates/results.json)
