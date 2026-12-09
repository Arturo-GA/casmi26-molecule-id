# Exp48. Full1 con seis vistas adicionales de Rypar

Añadir los seis espectros experimentales redujo el MRR@25 oficial del control local en 0,010485. Ninguna de las cuatro estructuras recuperables con el aducto positivo deshidratado entró en el top 25. Las dos estructuras con aductos únicos ya estaban en el top 25 y perdieron posiciones.

| Vistas del control local | Top 1 | Top 25 | MRR@25 |
|---|---:|---:|---:|
| Nativas | 1/43 | 12/43 | 0,058817 |
| Ampliadas | 1/43 | 12/43 | 0,048332 |
| Picos donantes cuando hay otra identidad del mismo aducto | 1/43 | 12/43 | 0,058817 |

La comparación aisló el efecto de las vistas sobre Full1. Los tres brazos puntuaron las mismas 23.876 combinaciones consulta–conectividad. Exp46 aportó 22.943 entradas en 34 consultas, 142 de ellas también presentes en Exp19. La verdad quedó en la unión en 29/43 y en Exp46 en 17/43. Los 80 registros nativos son idénticos a los primeros 80 del panel ampliado. Los scores coincidieron exactamente en las 37 consultas sin nueva vista y en las dos consultas sin donante en su brazo de control. Esta lista local se formó con la ventana por masa de Exp46 y las listas congeladas de Exp19. Los resultados corresponden a Full1 sobre esa lista fija.

| Estructura | Aducto añadido | Ventana de los rangos | Nativo | Ampliado | Donante |
|---|---|---|---:|---:|---:|
| mimulone H | `[M-H2O+H]+` | Exp46 | 104 | 181 | 216 |
| paulodiplacol A | `[M-H2O+H]+` | Exp46 | 60 | 26 | 133 |
| paulodiplacone A | `[M-H2O+H]+` | Exp46 | 113 | 147 | 182 |
| paucatalinone I | `[M-H2O+H]+` | Exp46 | 675 | 470 | 297 |
| Isoacteoside | `[M+NH4]+` | Unión | 2 | 13 | 2 |
| Balanophonin | `[M-H2O-H]-` | Unión | 9 | 12 | 9 |

Las cuatro verdades deshidratadas positivas quedaron fuera de las listas Exp19. En la unión completa, paulodiplacol A se movió del puesto 67 al 32 con los picos reales y al 146 con los donados. En el contraste pareado por aducto, los tres brazos dieron 0/4 top 25. El donante era de otra identidad a 15,9949 Da en tres casos y a 28,0313 Da en el cuarto. La corrección alinea el precursor y conserva las pérdidas neutras del donante. La distancia y el pequeño tamaño del grupo limitan la interpretación de los cambios por debajo del top 25. Para amonio y deshidratación negativa el brazo donante conservó las vistas nativas.

La capa de aductos de Full1 tiene 60 entradas. Los índices 0, 1, 2, 6 y 7 de las cinco especies observadas están en el diccionario y tienen conversión de masa neutra. La selección de bits coincidió por SHA-256 completo con la evidencia del replay. Para el checkpoint, el recibo remoto verifica tamaño y SHA-256 de los primeros y últimos 4 MiB, y el manifiesto guarda el SHA-256 completo del archivo local.

[Protocolo](PROTOCOL.md) · [Manifiesto previo a etiquetas](freeze.json) · [Puntuaciones](scores.parquet) · [Rutas Exp46](exp46_routes.json) · [Donantes](donors.json) · [Evaluación oficial](results.json) · [Rangos individuales](evaluated.csv) · [Archivo original Rypar](https://doi.org/10.5281/zenodo.16762591).
