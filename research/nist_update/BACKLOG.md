# Experimentos propuestos (4-oct-2026)

Lista de experimentos derivada de `ARCHITECTURES.md`. Complementa `IDEAS.md`: lo que ya
estaba allí aparece aquí con su evidencia nueva. Formato de cada uno:

- **Qué**: el cambio mínimo.
- **Por qué**: la evidencia (ajena salvo que diga otra cosa).
- **Medir**: panel de `VALIDATION.md`.
- **Aceptar si**: criterio.
- **Costo / riesgo**.

"Referencia ajena" es lo que midió otro en su pipeline: sirve para saber si nuestro
resultado es razonable, no como promesa. Criterio por defecto para aceptar: mejora mayor
que la dispersión entre semillas (~0.006 de LB predicho) en `enveda-np-examples` y en al
menos dos paneles más.

## Bloque 0. Instrumento de medida

Bloquea todo lo demás.

**E00. Clave de la métrica en todo el código.** Qué: función única (quitar estéreo,
tautómero canónico, InChIKey14) usada para deduplicar el pool, las listas y la evaluación;
SMILES de salida sin estereoquímica. Por qué: el anfitrión guarda las soluciones sin
estéreo; 8 % de duplicados tautoméricos. Medir: número de puestos liberados por lista.
Costo: horas. Riesgo: la canonicalización es lenta sobre 700k estructuras; precalcular.

**E01. Paneles C1, C2 e ISO por librería de origen.** Qué: los de `VALIDATION.md` §2 con
las fugas de §3 cerradas. Aceptar si: reproduce las referencias ajenas (C1 ≈ 0.9; C2 ≈ 0.5
solo con análogos). Costo: 1–2 días. Riesgo: ninguno; sin esto nada se puede medir.

**E02. Ruido propio.** Qué: el mismo pipeline con 8 semillas; el mismo notebook enviado
dos veces. Por qué: referencia ajena ±0.006. Sale: el umbral de decisión real.

**E03. Sonda solo-librería.** Qué: un envío con solo el canal de librería. Sale: A·c₁ con
nuestro motor (referencia 0.151–0.158).

## Bloque 1. Paridad (arquitectura A)

**E10. Limpieza de la librería.** Qué: quitar aductos inconsistentes a > 10 ppm (o
corregirlos si otro aducto los explica), dímeros, precursores fuera de 50–2 000, pares
idénticos con etiqueta distinta. Por qué: 6.9 % de filas afectadas; el test no tiene
dímeros. Medir: C1 y C2. Riesgo: quitar de más reduce análogos; medir recall de análogos.

**E11. Búsqueda de análogos al estilo medido.** Qué: un espectro representativo por
estructura (el de más picos; desempate a favor de timsTOF), consulta por espectro, máximo
por estructura. Por qué: 0.52 frente a 0.49 con tres por estructura; ~10× más rápido. Ya
está en `casmi26_v2.py`.

**E12. Sin tope de candidatos.** Qué: ninguna poda posterior a la ventana salvo guarda de
tiempo ≥ 500 ordenada por evidencia real. Por qué: tope de 80 por masa retiene 0.752 de
clase 2. Medir: retención por clase.

**E13. Fragmentación con parsimonia.** Qué: sobre el MetFrag-lite, probar por separado:
peso 0.6 a rupturas de dos enlaces; intensidad lineal; tolerancia 0.005 Da; hidrógenos de
−2 a +3. No probar: pesos de enlace a mano, tres enlaces, penalizar fragmentos
multi-vía. Por qué: ablación del foro, +0.023 fuera de muestra en el panel de isómeros.
Medir: ISO y C2, con la configuración ajustada en un panel y reportada en los demás.

**E14. Ranker calibrado.** Qué: GBDT sobre simulaciones C1 + C2; barrer el peso de clase
(0.30–0.60), la profundidad (6, 8, 10) y promediar 3 priors estrechos × ≥ 3 semillas. Por
qué: es la constante de más palanca; re-barrer tras cada canal nuevo. Riesgo: features de
procedencia (prohibidas).

**E15. Canal de huella con pesos públicos.** Qué: FPNet público (`casmi26-fp-models-v2`),
`f·z`, alimentando cada modelo con la entrada con la que se entrenó. Por qué: +0.033 la
primera vez que entró en el linaje público. Riesgo: validación contaminada si el modelo
vio las estructuras del panel; medirlo sobre todo por envío.

**E16. Ventana y sesgo de masa.** Qué: recall de la ventana a 5, 7, 8.5, 10 y 12 ppm con
y sin corrección de +1.4 ppm. Referencia ajena: 10 ppm es la menor sin pérdida.

## Bloque 2. Isómeros (arquitectura B)

**E20. ISDB como canal.** Qué: similitud de entropía de la consulta contra el espectro de
CFM-ID 4 de cada candidato que esté en ISDB (LOTUS), por polaridad; entra como features
del ranker. Por qué: prueba más barata de si un modelo directo añade algo; aprobado por el
anfitrión; cubre negativo. Medir: ISO y C2 restringidos a candidatos cubiertos; cobertura
de ISDB sobre el pool. Costo: 1–2 días, CPU. Riesgo: CFM-ID es el modelo directo más
débil; un resultado nulo no descarta E21–E24.

**E21. Modelo directo sin adaptar sobre los top-K.** Qué: ICEBERG y GLACIER con pesos de
MassSpecGym sobre los 50–60 mejores; features de `ARCHITECTURES.md` §3.5. Reportar por
aducto y polaridad. Por qué: es lo que hace el linaje público (0.373–0.405). Medir: ISO
por aducto. Aceptar si: mejora en `[M+H]+`; anotar qué pasa en el resto. Costo: GPU en la
corrida (ICEBERG ~40 predicciones por segundo en T4). Riesgo: fuera de `[M+H]+` puede
restar.

**E22. Afinar el modelo directo con train.parquet.** Qué: partir de los pesos de
MassSpecGym; todos los aductos del test; energía en eV; tramo final con timsTOF. Por qué:
P5; nadie público lo hizo. Medir: similitud espectral en espectros retenidos de timsTOF
por aducto, luego ISO. Costo: decenas de horas de GPU fuera de Kaggle o en varias
sesiones. Riesgo: las etiquetas de fragmentación (MAGMa) hay que generarlas para train.

**E23. Ajuste contrastivo contra isómeros.** Qué: sobre E22, pérdida de ranking con
señuelos de la misma fórmula (pool y PubChem) y mutaciones del grafo. Por qué: +14 a +19
puntos de top-1 en NIST'20 con GLACIER. Riesgo: empeora un poco la similitud espectral.

**E24. Biblioteca in silico del pool.** Qué: espectros predichos (E22/E23) para todo el
nivel 0, aductos principales, 20/40/60 eV, 20 picos; canal de búsqueda en CPU. Por qué:
cubre todos los candidatos y no solo los top-K; mantiene el envío en CPU; sirve para E42.
Medir: C2 e ISO frente a E21. Costo: 6–60 horas de GPU una vez, ~1.5 GB.

**E25. Especialista en isómeros.** Qué: segunda etapa entrenada solo con conjuntos de la
misma fórmula, con features relativas al grupo. Por qué: 98 % de los errores son de la
misma fórmula. Medir: ISO. Riesgo: dilución al pasar al MRR global (× ~1/3).

**E26. Consistencia con el análogo.** Qué: para los 3 mejores análogos y los 50 mejores
candidatos, puntuar si los picos desplazados y no desplazados son coherentes con el sitio
donde el candidato difiere del análogo. Por qué: único mecanismo propuesto para separar
derivados posicionales usando el análogo (ModiFinder supera al azar en 81 % de los pares).
Medir: ISO restringido a casos con análogo de similitud alta. Costo: medio; necesita
subestructura común entre candidato y análogo. Riesgo: pocos picos desplazados; moléculas
simétricas o cíclicas.

**E27. Limpieza guiada por la fórmula del candidato.** Qué: al puntuar un candidato
(fragmentación, modelo directo), usar solo los picos explicables como subfórmula suya.
Por qué: 93 % de los picos está por debajo del 1 %; Denoising Search. Medir: ISO. Riesgo:
el desfase de 0.5 mDa en positivo; usar tolerancia ≥ 5 mDa o corregir.

**E28. Reordenador cruzado pico–átomo.** Qué: modelo que puntúa el par (espectro,
candidato) con interacción tardía, entrenado con softmax sobre el conjunto real de
candidatos. Por qué: FLARE (43 % frente a 15–36 % de modelos globales) y complementario a
ellos. Costo: alto. Riesgo: investigación; dejarlo para después de E21–E25.

## Bloque 3. Pool por niveles (arquitectura C)

**E30. Medir cobertura.** Qué: para estructuras de librería "oscuras" (pocas fuentes),
fracción presente en COCONUT, PubChemLite y PubChem. Por qué: nadie sabe ρ; decide dónde
poner el esfuerzo. Riesgo: sesgo de selección (las de librería son más conocidas que la
clase 2 real).

**E31. Canal de PubChem en dos pasadas con ranuras.** Qué: replicar el canal público
(`f·z` parcial → 5 000 → completo → 25 fuera del nivel 0) e inserción por ranuras con la
compuerta pública. Por qué: línea base para E32; parte del salto público a 0.373. Medir:
C2x y un envío. Costo: GPU, ~7 s por molécula.

**E32. Calibrador de niveles.** Qué: sustituir las ranuras por
`P(nivel | molécula) · P(candidato | nivel)` y ordenar por probabilidad. Por qué:
`ARCHITECTURES.md` §1.1. Medir: C2 + C2x mezclados a varias proporciones; curva de
calibración. Aceptar si: no pierde frente a solo-nivel-0 en C2 y gana en C2x. Riesgo:
priors de nivel mal estimados; barrerlos.

**E33. PubChemLite como nivel intermedio.** Qué: 386k estructuras más, precalculables.
Por qué: mucho menos dilución que PubChem completo. Medir: C2 (dilución) y envío.

**E34. Prior de popularidad controlado.** Qué: solo como desempate, con peso barrido.
Referencia ajena: +0.002 con μ = 0.15. Riesgo: P10; no validarlo en paneles de librería.

## Bloque 4. Modelos (arquitectura D)

**E40. FPNet propio.** Qué: train + Enveda-180 de Zenodo, fusión de espectros, negativos
de ventana, selección de checkpoint en otra familia. Estimación ajena: +0.005 a +0.010.
Costo: 2–3 h de GPU por corrida.

**E41. Negativos de PubChem de la misma fórmula.** Qué: mezclar en los 63 señuelos
isómeros de PubChem. Por qué: prepara para E31/E32. Medir: C2x e ISO.

**E42. Preentrenamiento con la biblioteca in silico.** Qué: preentrenar el codificador
con los espectros simulados del pool y afinar con reales. Por qué: en benchmark, 9.6 % →
53.8 % de hit@1; es transductivo sobre el pool y por tanto apunta a la clase 2. Medir: C2
con estructuras cuyo espectro real nunca se vio. Riesgo: brecha simulado–real; mezclar
reales en cada lote.

**E43. Codificador jerárquico de varios espectros.** Qué: un vector por espectro y
atención sobre los espectros de la molécula, en vez de la lista fusionada. Medir: C2 por
número de espectros y por mezcla de polaridades.

**E44. Lotes con mitad timsTOF.** Qué: muestreo balanceado por instrumento y afinado final
con timsTOF. Por qué: 0.80 frente a 0.49. Medir: `enveda-np-examples`, que no puede
usarse para seleccionar.

## Bloque 5. Clase 3

**E50. Derivados de análogos.** Qué: los de `STRATEGY.md` capa 2, pero entrando por E32 y
ordenados por E26/E13. Referencia ajena: añadidos sin más, 0.337 → 0.335. Medir: retención
en C3 (descontando 3×) y C2x.

**E51. Generador ya entrenado.** Qué: FRIGID base con el MIST de MassSpecGym; 100+
muestras, orden por frecuencia y por el modelo directo; entra por E32. Costo: ~6.6 s por
espectro en GPU buena, más en T4. Riesgo: fuera de `[M+H]+` y por encima de 500 Da rinde
poco; necesita fórmula.

**E52. Compuerta "fuera del pool".** Qué: clasificador por molécula con features de
ranking (probabilidad del primero, margen, entropía de la lista, tamaño del conjunto).
Referencia ajena: AUC 0.627 con una compuerta simple. Aceptar si: AUC claramente mayor;
si no, la clase 3 se queda sin entrar arriba.

## Bloque 6. Cierre

**E60. Fusión de motores.** Qué: fusión por rango recíproco de dos pipelines con errores
distintos. Referencia ajena: +0.008.

**E61. Dos envíos finales distintos.** Qué: uno conservador (A o B) y uno agresivo (C o
D). Por qué: el privado tiene otras ~270 moléculas y quizá otra mezcla de clases.

## Descartado con evidencia

Amplía la sección equivalente de `IDEAS.md`.

| Idea | Evidencia |
|---|---|
| PubChem completo unido al pool sin calibrar | 0.73 → 0.38 de clase 2; +0.002 de LB |
| Ventana de candidatos más ancha que 10 ppm | ±20: 0.509, ±30: 0.500 |
| Tope de candidatos por masa o por similitud de librería | −0.053 de LB |
| Re-hipotetizar aductos en test | 0 de 250 fallos en datos de Enveda |
| Filtrar candidatos por fórmula predicha | reduce 1.4× |
| Banderas de pertenencia a bases curadas, NP-likeness, `src` | fuga en validación; daño o nada en LB |
| Patrón isotópico M+1 | +0.011, usable en 41 % |
| Pesos de enlace a mano; rupturas de 3 enlaces; penalizar fragmentos multi-vía | −0.002, −0.031, −0.015 |
| Huella de consenso suave en lugar del máximo sobre análogos | 0.43 frente a 0.52 |
| Normalizar similitud de análogo por instrumento | 0.517 frente a 0.521 |
| Más análogos; ventana de análogos ±400; tres espectros por estructura | plano; plano; 0.49 frente a 0.52 |
| Promediar logits de modelos de huella distintos; aumentación en inferencia | no suma; resta |
| Reponderar análogos por ajuste a la huella predicha | 0.521 → 0.512 |
| Similitud de librería como término aditivo fijo | clase 2 de 0.52 a 0.27 |
| Priors de clase anchos (0.30 y 0.60) | peor que cualquier prior entre 0.30 y 0.50 |
| Corte de intensidad fijo de 5 % o más | quita ~50 % de iones plausibles |
| FIORA para energías altas | coseno 0.29 con cobertura de 32 % |
| LLM genérico para elegir isómero | respuesta en último lugar en el ejemplo del foro |
| CCS / movilidad iónica | excluido del test |
| SpecBridge y GLMR como referencia | caen a 6.7 % y 7.6 % al corregir el benchmark |
| Generación de SMILES como estrategia principal | top-10 de ~4 % con splits limpios; el MRR la castiga |
| Candidatos nuevos solo en los puestos 16–25 | techo de +0.024 aunque acertaran todos |
| Fijar estructuras por `molecule_id` del archivo visible | fuga pendiente de corrección |
| Cualquier cosa entrenada con NIST | descalifica |

