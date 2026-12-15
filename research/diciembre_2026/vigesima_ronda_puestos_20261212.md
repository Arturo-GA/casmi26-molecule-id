# CASMI 2026, ronda 20: ¿estamos regalando puestos de los 25? (12-dic-2026, ~14:00 UTC)

Con el código del scorer ya identificado, y sabiendo que las entradas vacías se descartan antes del tope de 25, un puesto ocupado por una candidata imposible es peor que un puesto vacío: si se vacía, todo lo que está debajo sube un lugar. Esta ronda mide cuántos puestos así hay.

## 1. Medición (dato)

Script `/tmp/r20/waste.py`. Por cada candidata: quito la estereoquímica, canonicalizo el tautómero y tomo el InChIKey14, igual que el scorer, y marco cuatro desperdicios posibles: clave repetida dentro de la misma lista, SMILES de varios componentes (el scorer no desala, así que nunca puede acertar), SMILES que no parsea, y masa neutra fuera del rango 157–1159 Da del test.

| Archivo | Filas | Candidatas | Claves repetidas | Multicomponente | No parsea | Fuera de rango |
|---|---:|---:|---:|---:|---:|---:|
| Rypar, `baseline_submission` | 43 | 1075 | 1 | 0 | 0 | 0 |
| Rypar, `replay_ranked` | 43 | 1075 | 0 | 0 | 0 | 0 |
| CIeaD, `replay_ranked` | 200 | 4951 | 0 | 0 | 0 | 426 |

## 2. Conclusión: no hay nada que ganar aquí

**Los puestos no se están regalando.** Una sola clave repetida en 1075 candidatas, cero sales, cero SMILES rotos. La deduplicación del stack ya funciona a nivel de la métrica, no solo del SMILES canónico.

Los 426 de CIeaD fuera del rango 157–1159 Da no son un defecto: el pool de candidatas se arma por la masa del precursor observado, así que en una consulta real cuyo precursor cae dentro del rango, las candidatas también caen dentro. Ese 8,6 % refleja que los estándares de CIeaD incluyen moléculas más pequeñas que el mínimo del test, no un fallo de la lista.

**Cierro V-1 de la ronda 19 con resultado negativo.** No vale gastar tiempo del cierre en esto. Es un resultado útil porque descarta una vía barata que parecía prometedora.

## 3. Hallazgo colateral, y es una advertencia de método

Al auditar la salida local de la corrida del 0,531 (`baseline/kaggle_v1_outputs/submission.csv`, 400 filas) encontré esto:

- **388 de las 400 filas traen una sola candidata.** Solo 12 traen las 25.
- El log lo explica: `"is_rerun": false`, `"lib_hit_molecules": 12`, `"with_rerun": 12`. En la corrida de *commit*, que es sobre el test visible, las etapas pesadas solo procesan 12 moléculas. El trabajo real ocurre en el *rerun* sobre el test oculto, cuya salida Kaggle no entrega.

**Inferencia:** cualquier comparación entre archivos `submission.csv` descargados de corridas de commit está comparando un esqueleto, no el producto. Eso incluye comparar hashes o contar filas cambiadas entre dos versiones. Es coherente con la advertencia que ya está en CLAUDE.md, que un puntaje público igual a dos decimales no demuestra predicciones idénticas, y le pone el mecanismo: el 97 % de las filas de la corrida local no se parece a lo que se evalúa.

**Consecuencia práctica:** la única forma de auditar la calidad de las listas es sobre los replays de panel, que sí tienen las 25, o sobre una corrida con el test visible sustituido por un sustituto de 400 moléculas que fuerce el camino completo. Si alguien quiere comprobar un cambio de inserción, tiene que mirar los replays, no el `submission.csv` del commit.

## 4. Qué queda en pie

De las propuestas abiertas, el orden por evidencia sigue siendo:

1. **R-2**, la puerta de confianza del líder, porque habilita R-1 y U-1.
2. **U-1**, padres dentro del test: 8 de los 22 fallos de Rypar son alcanzables con las reglas que ya existen.
3. **R-1**, inserción condicional del bloque VT.
4. **T-1**, elegir el bloque con el simulador, con el riesgo declarado de que nadie ha medido la separación de isómeros de posición.

Cerradas con resultado negativo: V-1 (esta ronda), el prior de sitio del NP score sin medir (ronda 14), ampliar reglas de biotransformación (ronda 19), reservas de cola por acuerdo de motores (ronda 15).
