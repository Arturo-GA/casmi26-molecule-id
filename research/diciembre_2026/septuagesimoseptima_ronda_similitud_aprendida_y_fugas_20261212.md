# Ronda 77 — Similitud aprendida (MS2DeepScore) y el papel de fugas de MassSpecGym

Fecha: 12-dic-2026. Carril: búsqueda de recursos externos. Nada de esto toca el par final A+B
salvo donde se indica.

## 1. MS2DeepScore 2.11.1 — recurso nuevo, utilizable, sin NIST

**Dato.** Red siamesa que predice la similitud estructural (Tanimoto) entre dos espectros.

| Punto | Valor | Fuente |
|---|---|---|
| Versión / fecha | 2.11.1, 19-nov-2026 | PyPI |
| Licencia código | Apache-2.0 | PyPI |
| Python | 3.11–3.13 declarados; rueda `py3-none-any` | PyPI |
| Dependencias | matchms 1.0.0 (pura), chemap (MIT, pura), onnxscript (MIT, pura), numba, torch ≥2.4, scikit-learn | PyPI |
| Pesos | Zenodo 17826815, `ms2deepscore_model.pt` 416,1 MB, CC BY 4.0 | Zenodo |
| Entrenamiento | «> 500 000 MS/MS combinados de GNPS, Mona, MassBank y MSnLib» | README del repo, línea 71 |
| NIST | no aparece en README ni en el registro de pesos | verificado |

**Inferencia.** Las dependencias tienen rueda cp313, así que es el primer modelo de similitud
aprendida de esta ronda que sí podría correr en Kaggle (offline, con los pesos subidos como
dataset propio, lo que exige pedido explícito a Arturo). Aporta una similitud espectro-espectro
mejor que el coseno para el canal de análogos y para la clase 1 (≈16 % del test). No aporta nada
a las clases 2 y 3, que son el 84 %, porque esas no tienen espectro de referencia.

**Caveat.** Sus bibliotecas de entrenamiento son Orbitrap y QTOF; el test es 100 % Bruker
timsTOF. El desplazamiento de dominio no está medido por nadie para timsTOF.

**MS2Query queda cerrado.** Fija `ms2deepscore==2.0.0` y `torch<2.6`; torch < 2.6 no tiene rueda
cp313, así que no se instala en Kaggle. (Dato: metadatos de PyPI de ms2query 1.5.4.)

## 2. «MassSpecGym in the Wild» (arXiv 2606.19624) — cómo se inflan estos resultados

**Dato.** Auditan el primer año de MassSpecGym y encuentran problemas de evaluación en «al menos
18 de 26» artículos. Cifras que importan:

- Canonicalización desigual entre verdad y señuelos: DreaMS+ChemBERTa cae de 82,41 % a 6,70 %
  de acierto@1; Chemformer de 63,89 % a 7,60 %; un clasificador de formato de ChemBERTa, 99,66 %
  a 8,20 %.
- Fórmula verdadera como filtro: la recuperación aleatoria sube de 0,43 % a 12,98 %.
- Aumentación con espectros sintéticos contaminados: MIST 47,01 % → 40,31 % sin fuga, → 9,57 %
  sin aumentación.
- Líneas base ciegas al espectro: el orden por defecto de PubChem llega a 49,98 % de acierto@1.
- De novo: MIST+MolForge 31,75 % → 3,29 %; FRIGID 18,29 % → 9,05 % → 4,97 %.

**Inferencia (crítica, útil para no perder tiempo).** El tablero público de recuperación de
MassSpecGym lista SpecBridge con 84,695 % de Recall@1 y GLMR con 68,478 %, frente a MVP 13,961 %
y MIST 10,942 %. Las dos cifras altas están en el mismo rango exacto que el artefacto de
canonicalización que el artículo desmonta (82,41 %). **Recomendación: no perseguir SpecBridge ni
GLMR** sin ver primero su protocolo de canonicalización.

**Lo aprovechable.** El repositorio `harrylaucngd/msms-models` es MIT y publica checkpoints sin
fuga en HuggingFace (`harrylau/msms-models`), entre ellos MIST reentrenado y MIST *4M-aug*. Las
reglas de CASMI permiten explícitamente «MassSpecGym y los modelos entrenados con él». Su entorno
fija Python 3.11 y DGL 1.1.3 **solo** para ICEBERG y GLACIER; el carril de MIST no usa DGL, así
que es el único de esa familia que no choca con cp313. Es trabajo de después del cierre: montar
MIST offline en dos días no es realista.

## 3. Medición propia: la clave tautomérica y las plazas desperdiciadas

Hipótesis: si una etapa del stack deduplica por InChIKey14 **directo** y la métrica compara por
InChIKey14 **del tautómero canónico** (Exp15 documentó que el evaluador canonicaliza tautómeros
con RDKit 2026.03.3, y que UNIQ, NPX, NPF, E180X y VT usan la clave directa), dos candidatos
distintos para el stack pueden ser la misma identidad para la métrica, y cada colisión gasta una
plaza de las 25.

**Dato 1.** Sobre las 334 verdades del panel con SMILES recuperable, la clave directa difiere de
la clave métrica en **39 de 334 (11,7 %)**. El coste es 10,2 ms por estructura, o sea ~102 s para
las 10 000 estructuras de un envío completo: cabe de sobra en el notebook.

**Dato 2 (cierra el carril).** Audité la lista final de 200 consultas del panel CIeaD
(`exp03/base531/ciead/results/submission_reference.csv`, 4 945 candidatos): **0 duplicados por
clave directa y 0 por clave métrica**. Ninguna consulta gasta una plaza en una identidad repetida.

**Conclusión.** La hipótesis queda refutada con medición propia: no hay plazas que recuperar por
esta vía. No hay nada que pedirle a experimentos.

## 4. Subproducto: dos verdades del panel con etiqueta discordante

Al recalcular, 36 de las 37 discrepancias entre el SMILES guardado y la clave puntuada se explican
porque son **tautómeros entre sí**, que es justo lo que la métrica normaliza: comportamiento
correcto. Queda **una** que no: `myco / Colpomenoic acid A`, cuyo SMILES guardado es C24H35NO6 y
no es tautómero de la clave puntuada. Es la segunda de este tipo en los paneles, después del
isoacteósido de rypar que Exp03 ya registró en `label_qc.json`. Afecta a 1 de 357 consultas: ruido,
no sesgo, pero conviene que quede anotada.

## Fuentes

- https://pypi.org/project/ms2deepscore/ y https://zenodo.org/records/17826815
- https://raw.githubusercontent.com/matchms/ms2deepscore/main/README.md
- https://arxiv.org/html/2606.19624v2 (MassSpecGym in the Wild)
- https://raw.githubusercontent.com/harrylaucngd/msms-models/main/README.md y docs/install.md
- https://www.sota2.com/research/sota/molecule-retrieval-on-massspecgym-test
- Repo: experiments/sesion_20261208/exp15/RESULTADOS.md (receta de clave del evaluador)
