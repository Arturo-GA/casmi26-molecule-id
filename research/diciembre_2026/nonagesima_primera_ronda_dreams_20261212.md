# Ronda 91 — DreaMS: pesos limpios, paquete que no entra en cp313

Fecha: 12-dic-2026. Motivo: en TIMS-Bench, el propio Enveda compara tres métodos de anotación sobre
timsTOF y uno es **similitud DreaMS** (los otros dos son entropía espectral y coseno). Es evidencia
externa de que DreaMS transfiere al instrumento del test, que es justo lo que no sabemos de
MS2DeepScore.

## Dato

| Punto | Valor | Fuente |
|---|---|---|
| Licencia del código | **MIT** (Roman Bushuiev, 2024) | `LICENSE` del repo |
| Pesos preentrenados | Zenodo 10997887 | README |
| Preentrenamiento | autosupervisado sobre **GeMS** (GNPS Experimental Mass Spectra, minado de MassIVE), picos enmascarados y orden de retención | README y resumen del artículo |
| NIST | no aparece | verificado en README y `setup.py` |
| Ajuste fino | similitud espectral, propiedades químicas, detección de flúor | README |
| Extra | DreaMS Atlas, red molecular de 201 millones de espectros | README |

## El bloqueo, y es duro

`setup.py` fija: `numpy==1.25.0`, `numba==0.58.0`, `torch==2.2.1`, `pytorch-lightning==2.0.8`,
`pandas==2.2.1`, `pyarrow==15.0.2`, `rdkit==2023.9.6`, `pyopenms==3.4.0`, y su instalación
recomendada crea un entorno con `python==3.11.0`.

Ninguna de esas versiones de numpy, numba ni torch tiene rueda cp313. **Tal como se distribuye, no
se instala en Kaggle.** Las salidas serían dos, ambas con trabajo: levantar el checkpoint con un
torch moderno sin el paquete, o precalcular las representaciones fuera de Kaggle y subirlas como
dataset. La primera es la de siempre con modelos viejos: los pesos suelen cargar, el código de
alrededor es el que rompe.

## Distinción importante, para no mezclar con la ronda 77

El artículo de auditoría (arXiv 2606.19624) desmonta **DreaMS + ChemBERTa** como método de
recuperación: cae de 82,41 % a 6,70 % de acierto@1 al igualar la canonicalización entre verdad y
señuelos. Eso es un fallo del montaje de recuperación, **no de la representación**. Usar DreaMS como
similitud espectro-espectro no está afectado por ese artefacto. Conviene no confundir las dos cosas
al citar el aviso.

## Comparación con MS2DeepScore, que es el otro candidato del mismo carril

| | MS2DeepScore 2.11.1 | DreaMS |
|---|---|---|
| Licencia | Apache-2.0 | MIT |
| Entrenamiento | >500 000 espectros de GNPS, Mona, MassBank, MSnLib | GeMS, millones de espectros de MassIVE |
| NIST | no | no |
| cp313 | **sí** (rueda pura, deps con cp313) | **no**, por los pines |
| Evidencia en timsTOF | ninguna conocida | la comparación del propio Enveda en TIMS-Bench |

Resumen: MS2DeepScore entra en Kaggle pero no sabemos si transfiere a timsTOF; DreaMS tiene
evidencia de transferencia pero no entra sin trabajo. Ninguno es para antes del cierre.

## Addenda (ronda 92) — el hueco de MS2DeepScore en timsTOF sigue abierto

Busqué evaluación publicada de MS2DeepScore sobre timsTOF o movilidad iónica y no encontré ninguna
que lo midiera en ese instrumento. Su artículo de 2021 y el de polaridades cruzadas de 2024-2025
trabajan con bibliotecas públicas de Orbitrap y QTOF. Así que la casilla «evidencia en timsTOF» de
la tabla de arriba sigue vacía para MS2DeepScore, y no por falta de búsqueda: por falta de estudio
publicado. Si alguien lo usa en el test, sería el primero en medirlo ahí.
