# Exp77. Una prueba técnica timsTOF ciega

**14-Deoxy-17-hydroxyandrographolide** quedó en el puesto **29 de 8.855** conectividades en Full1 con el universo completo de pool y PubChem. Con PubChem principal solo quedó **28 de 8.844**. Fue un fallo de top 25 en ambos controles. La candidata exacta estaba disponible en la ventana de PubChem principal, en su fila 53.585.951. El manifiesto de custodia registra que la identidad no estuvo expuesta en train. [Resultados y custodia](results.json)

| Regla | Resultado para la identidad exacta |
| --- | --- |
| Full1 con PubChem principal | #28 de 8.844 |
| Full1 con PubChem principal, delta, growth y pool | #29 de 8.855 |
| ICEBERG H+ fresco con picos reales | #112 de 188 |
| ISDB global v5 con picos reales | #69 de 94 |
| ICEBERG H+ fresco con picos donantes | #113 de 188 |
| ISDB global v5 con picos donantes | #41 de 94 |
| Regla de acuerdo y cola Exp19 | Se abstuvo con picos reales y donantes |
| Atlas H+ de fórmula | Se abstuvo por falta de un banco local completo para C₂₀H₃₂O₅ |

La ventana mantenía sus 188 perfiles ICEBERG completos. En ambos brazos discreparon los líderes y el cruce de los cinco primeros quedó vacío. Se puntuaron las 11.744 filas de PubChem principal, una de growth, cero de delta y 267 del pool principal, con una ventana de ±10 ppm. La fórmula inferida coincidió en los tres primeros de Full1. El donante mantuvo sin cambios el precursor de entrada, el aducto, el modo y la energía. [Ventanas y hashes](catalogue_freeze.json) · [Decisiones H+](compact_blind.json) · [Comprobación Atlas](atlas_blind.json)

Se verificó el sello de las listas antes de abrir la etiqueta. La comparación corresponde a una sola adquisición en CPU, con Full1 como control local y sin replay nativo de .531. Este caso mide si la ruta completa del catálogo puede recuperar y ordenar una estructura existente. [Protocolo](PROTOCOL.md) · [Sello anterior a la etiqueta](final_blind_freeze.json)
