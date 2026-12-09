# Exp65. MINE 2.1 con CFM-ID y Full1

La prueba prefijada recuperó **cero omisiones** en 32 consultas y conservó todos los aciertos. MINE contenía 10 respuestas, nueve con espectro CFM-ID. Las dos estructuras que faltaban en los catálogos principales también quedaron fuera de MINE. En los dos daphnanos exploratorios ya conocidos, Full1 colocó las estructuras de MINE en los puestos **2 y 3**, entre 1.533 y 766 alternativas. Sus registros MINE carecían de espectro CFM-ID. [Evaluación](evaluation.json) · [Predicciones selladas](freeze.json) · [Protocolo](PROTOCOL.md)

## Cohorte por hash y masa

| Panel | Consultas | Aciertos iniciales | Verdad en MINE | Verdad con CFM-ID | Top 25 CFM real / donante | Top 25 Full1 real / donante |
|---|---:|---:|---:|---:|---:|---:|
| Rypar | 8 | 6 | 2 | 2 | 1 / 1 | 1 / 0 |
| CIeaD | 8 | 6 | 6 | 6 | 1 / 0 | 3 / 2 |
| Myco | 8 | 8 | 1 | 1 | 0 / 0 | 0 / 0 |
| MFSA Exp29 | 8 | 5 | 1 | 0 | 0 / 0 | 1 / 1 |
| Total | 32 | 25 | 10 | 9 | 2 / 1 | 5 / 3 |

Las 32 consultas resultaron protonadas. Se conservaron 39.469 candidatas por consulta y conectividad acumuladas, con mediana de 789 por ventana. De ellas, 28.828 tenían perfil positivo utilizable. Los 32 donantes fueron del mismo panel y aducto, con diferencia mediana de masa de 2,08 Da. En las 31 ventanas con puntuación CFM real y del donante, los rankings puros dieron MRR@25 0,02151 y 0,00215. Full1 sobre las 32 ventanas dio 0,03367 y 0,03745. La masa sola dio cero top 25. [Cohorte ciega](cohort.json) · [Filas y rangos](evaluation.json)

Capsiate fue la única de las siete omisiones iniciales presente en MINE. Quedó 1.231 de 1.382 con CFM-ID y 1.612 de 1.681 con Full1. Ya tenía representación en PubChem, COCONUT y el pool principal. Tomentone C y tomentodiplacone G fueron las dos identidades fuera de las fuentes estudiadas. La búsqueda PubChem emplea el índice de claves original y métrica del tier congelado, con 2.027 filas sin clave indexada de 105.875.489. Para los demás catálogos se verificó la conectividad y la ventana de ±10 ppm. [Cruce estructural](evaluation.json)

La política CFM hizo una sustitución de la plaza 25 con el espectro real y una con el donante. Ambas mantuvieron el MRR@25 inicial de **0,392626**. El control de masa se abstuvo por empate en todas las consultas. Al partir de Exp64 brazo 2 y del Full1 local con PubChem y pool principal de Exp62 en MFSA, hubo nueve omisiones iniciales y se repitieron el resultado de cero rescates, cero pérdidas y ΔMRR@25 = 0. El Top 25 puro de MINE tampoco añadió identidades sobre esas listas. [Comparadores](COMPARADORES.md) · [Sello de la sensibilidad](current_freeze.json)

## Seis coincidencias de cobertura conocidas

| Verdad | Ventana | Rango inicial | CFM real / donante | Full1 real / donante |
|---|---:|---:|---:|---:|
| Eupalinolide O | 1.910 | Fuera | 209 / 154 | 216 / 249 |
| Triglochinic acid | 636 | 8 | 60 / 469 | 20 / 13 |
| Lavandoside | 1.573 | 2 | 193 / 799 | 1 / 98 |
| Gypsogenin | 3.908 | 3 | Sin picos útiles en la vista real / 2.360 | 311 / 2.884 |
| Daphnepedunin J, DA02 | 1.533 | Sin replay | Sin CFM / sin CFM | **2 / 4** |
| Daphnepedunin I, DA05 | 766 | Sin replay | Sin CFM / sin CFM | **3 / 26** |

Las cuatro estructuras CIeaD ya estaban en PubChem. DA02 y DA05 siguen fuera de los catálogos congelados examinados y quedaron fuera de Exp38 y Exp42. Por masa sola empatan entre 880 y 396 identidades, respectivamente. El rendimiento de Full1 en ambos aísla una posibilidad de ordenamiento después de ampliar el universo. Los dos estándares formaban parte de Exp18 y motivaron el ensayo. La evaluación ciega adicional aportó cero recuperaciones independientes de bibliotecas. [Auditoría anterior](../research_wide/CATALOGOS_DE_REDES.md) · [Procedencia y RMN MFSA](../exp18/mfsa_panel/README.md)

Se archivaron 37 respuestas públicas con SHA-256 por cuerpo y gzip. Los 86,6 MB recibidos ocupan 23,1 MB. Sobre estas ventanas el ensayo funciona offline, incluidos Full1 y los donantes. Quedó sin verificar una distribución completa de MINE 2.1 para abrir ventanas arbitrarias offline. Las consultas externas contenían únicamente masas escalares. [Activos y límites de acceso](FUENTES.md) · [Recibos](retrieval.json)
