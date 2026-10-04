# Reglas, por prioridad

Todas las reglas de las páginas 02–09 en una lista, ordenadas por cuánta evidencia
tienen y cuánto mueven el score. El código entre paréntesis lleva a la página donde
está el detalle y la fuente.

Evidencia: **[LB]** medido en el leaderboard por otro equipo · **[foro]** medido en la
validación de otro · **[paper]** · **[host]** · **[lectura]** hipótesis nuestra.

## A. Bloqueantes: sin esto lo demás no se puede medir o no cuenta

| # | Regla | Evidencia |
|---|---|---|
| A1 | Nada de NIST, METLIN ni librerías de fabricantes, ni modelos entrenados con ellos. Excepción única: CFM-ID 4. (L1) | [host] |
| A2 | Agrupar, unir, deduplicar y partir por la **clave del scorer** (InChIKey14 tras canonicalizar tautómeros con RDKit 2026.03.3), no por el `inchikey14` almacenado. (D3, V1, K5) | [foro] |
| A3 | Validación con identidades disjuntas y **cero auto-coincidencias** de librería en el conjunto retenido. `enveda-np-examples` retenido por nombre de librería no vale. (V1, V2) | [foro] [LB] |
| A4 | Panel de isómeros de la misma fórmula como métrica de desarrollo, construido desde más de un dataset. (F1, V6) | [foro] |
| A5 | Todo lo que dependa de las masas del test se calcula dentro de la corrida. Nada precalculado con el test visible. | [foro] |
| A6 | No construir sobre la fuga de `molecule_id`. | [foro] |
| A7 | Solo SMILES válidos en la lista; 25 siempre; sin duplicados por clave del scorer. (K5) | [host] [LB] |

## B. Lo que movió el leaderboard a otros

| # | Regla | Efecto reportado | Evidencia |
|---|---|---|---|
| B1 | Modelo espectro→huella leyendo todos los espectros de la molécula a la vez, con aducto, polaridad y energía. | base de todas las recetas > 0.30 | [LB] |
| B2 | Simulador de espectro (ICEBERG / GLACIER con pesos MassSpecGym) reordenando **dentro de cada grupo de la misma fórmula**, con z-score por grupo. (F2) | +0.013 | [LB] |
| B3 | GLACIER solo en espectros `[M+H]+`. (F3) | +0.006 | [LB] |
| B4 | Prior de popularidad de PubChem, `log(1+sustancias) + log(1+artículos)`, como término aditivo pequeño (0.15–0.25) sobre el score estandarizado. Nunca sobre candidatos generados. (K1) | +0.014 | [LB] [paper] |
| B5 | Segundo motor independiente y fusión por rangos recíprocos `1/(3+r₁) + 0.6/(3+r₂)`, solo cuando no hay match fuerte de librería. (K3) | ≈ +0.015 a +0.02 (mezclado con un cambio de base) | [LB] |
| B6 | Canal solo-PubChem con compuerta (`lib_max < 0.9`) e inserción por ranuras fijas. (K4) | incluido en la receta de 0.37–0.39 | [LB] |
| B7 | Reconsiderar la restricción solo-CPU: B2 necesita GPU y la GPU está permitida. (F8) | — | [lectura] |

## C. Reglas de NIST y de la literatura para los canales que ya tenemos

| # | Regla | Evidencia |
|---|---|---|
| C1 | Canal de análogos al estilo de la búsqueda híbrida: emparejar pico a pico con desplazamiento ΔM y **repartir la abundancia** cuando un pico coincide directo y desplazado. (B1) | [paper] |
| C2 | No limitar ΔM; convertir "ΔM es una transformación conocida" en feature. (B2) | [paper] |
| C3 | Análogos: más peso a la vista de **baja energía** (20 eV); exigir ≥ 6 picos emparejados; bajar la nota con pocos picos. (B4, B5) | [paper] |
| C4 | Usar decenas de análogos, no el mejor; añadir la media sobre los vecinos estructurales del candidato además del máximo. (B6) | [paper] |
| C5 | Desconfiar de la evidencia de análogo cuando el espectro es la pérdida de un conjugado (azúcar, glucurónido, sulfato). (B7) | [paper] |
| C6 | Un hit de identidad con la misma masa puede ser un isómero: no anclarlo sin evidencia que separe isómeros. (B8) | [paper] |
| C7 | Piso de intensidad por canal y por lado: 1 % para identidad, 0.1–0.2 % + top-k para análogos y fragmentos. No "limpiar más" la librería curada. (P1, D4) | [paper] [foro] |
| C8 | Sin peso por m/z. Exponente de intensidad a probar por canal {1, 0.5, 0.25, regla de Li}. No pesar espectros con un pico dominante (> 70 % de la intensidad). (P7) | [paper] |
| C9 | Excluir la zona del precursor de la similitud; usar su intensidad relativa como feature. (P4) | [paper] |
| C10 | MetFrag-lite parsimonioso: 2ª ruptura a 0.6×, intensidad lineal, 0.005 Da, H de −2 a +3, sin 3ª ruptura. (F4) | [foro] |
| C11 | Pérdidas neutras con fórmula como evidencia **solo positiva**, tolerancia ≤ 0.005–0.01 Da. (F5) | [paper] |
| C12 | Masa neutra = mediana sobre todos los espectros de la molécula; ventana 8.5–10 ppm; no re-hipotetizar aductos del test. (M1–M3) | [foro] |
| C13 | Limpiar la librería: formiatos mal etiquetados, precursores a > 20 ppm, dímeros, duplicados, pares idénticos con etiquetas en conflicto, espectros de < 3 picos. (D2) | [foro] |
| C14 | Entrenar modelos y rankers con negativos de la **misma fórmula**. (F7) | [paper] |
| C15 | Promediar semillas del ranker; features de margen entre primero y segundo y de tamaño del grupo de fórmula. (K6) | [foro] [paper] |

## D. Hipótesis nuestras, baratas de probar

| # | Hipótesis | De dónde sale |
|---|---|---|
| D1 | Piso en **cuentas absolutas** para la consulta, usando `base_peak_intensity`. (P2) | código de Enveda-180 |
| D2 | Filtrar picos por **subfórmula** de la fórmula del candidato (10 mDa, admitiendo radicales). (P3, M5) | Kong 2025 |
| D3 | Restar ~0.5 mDa a los m/z en modo positivo antes de asignar subfórmulas. (M6) | hilo [743395](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/743395) |
| D4 | Peso por masa relativa (α ≈ 1.8) y por rareza del fragmento en MetFrag-lite. (F4) | Ruttkies 2016 |
| D5 | Tolerancia híbrida `max(0.005 Da, 20 ppm)`. (P6) | NIST usa ppm |
| D6 | Para aductos en fuente (`[M-H2O+H]+`…), buscar sin filtro de precursor contra espectros `[M+H]+`. (B9) | modo "en fuente" de NIST |
| D7 | Localizar la modificación con los picos desplazados para desempatar derivados isoméricos. (B10) | ModiFinder |
| D8 | Simulador propio ajustado con `enveda-180` para predecir intensidades en estilo timsTOF. (F, §5) | hilo [744343](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/744343) |
| D9 | Comparar intensidades relativas entre energías para isómeros de posición. (F6) | Cooper 2019 |
| D10 | Unir picos casi duplicados en los espectros fusionados. (P8) | código de Enveda-180 |

## E. Lo que no hay que hacer (ya lo pagó otro)

| # | No hacer | Costo medido |
|---|---|---|
| E1 | Ampliar el generador de clase 3 sin compuerta | −0.024 [LB] |
| E2 | Un router aprendido que ponga primero a PubChem | −0.069 [LB] |
| E3 | Añadir PubChem entero como pool sin un separador de isómeros | de ruido a catastrófico [LB] [foro] |
| E4 | Flags de bases curadas o NP-likeness como features de orden | baja el LB [foro] |
| E5 | Permitir una tercera ruptura de enlace en la fragmentación in-silico | −0.031 [foro] |
| E6 | Ajustar el modelo de huellas con `enveda-180` y validar en np-examples | 0.337 → 0.328 [LB] |
| E7 | Ajustar hiperparámetros y medir en el mismo panel | infla 2.8× [foro] |
| E8 | Simular clase 3 borrando la respuesta del pool | sobreestima 3× [foro] |
| E9 | Elegir entre variantes con el LB público | ruido ±0.016 [foro] |
| E10 | Invertir en "acertar la fórmula" para candidatos de base de datos | peso 0 en 10 de 10 particiones [foro] |
| E11 | Re-hipotetizar el aducto de las consultas del test | 0 de 250 lo necesitan [foro] |
| E12 | Pesos de propensión de enlace escritos a mano | −0.002 [foro] |

## Orden sugerido

1. A2–A4: clave del scorer, partición limpia y panel de isómeros. Sin esto no se
   distingue una mejora de un artefacto.
2. C13, C7, C12: limpiar la librería y fijar el preprocesamiento por canal.
3. C1–C4: reescribir el canal de análogos como búsqueda híbrida.
4. B1: modelo de huellas. Es el escalón obligatorio.
5. B2–B4: simulador dentro del grupo de fórmula y prior de popularidad.
6. B5: fusión con un segundo motor.
7. D1–D10, una por una contra el panel de isómeros.
