# Ajustar las intensidades de ICEBERG a Enveda

En 210 productos naturales de Enveda cuya identidad y cuyo esqueleto genérico se excluyeron del ajuste, el coseno medio del espectro verdadero pasó de **0,42654 a 0,43776**. El cambio fue +0,01121, con IC 95 % por familia de +0,00643 a +0,01617. Las intensidades permutadas durante el entrenamiento dieron 0,38870. Se entrenó con 136.680 picos de 2.278 espectros de 1.142 estructuras de Enveda-180. Se evaluaron 317 espectros retenidos y se promedió por identidad. La prueba reproduce una parte de la idea divulgada por SpectraAI. El checkpoint público de ICEBERG y el ajuste superficial son decisiones propias. [Declaración del equipo](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/765430) · [Protocolo](PROTOCOL.md) · [Aprendizaje](learning.json)

| Colección | Aciertos top 1 del predictor solo, antes → después | Primeros puestos ganados / perdidos por la lista final | Cambio de MRR@25 final | Rescates nuevos / pérdidas de cobertura |
|---|---:|---:|---:|---:|
| Rypar, 43 | 9 → 8 | 0 / 0 | −0,00194 | 0 / 0 |
| CIeaD, 200 | 51 → 45 | 0 / 2 | −0,00708 | 0 / 0 |
| Myco, 51 | 13 → 14 | 2 / 0 | +0,02790 | 0 / 0 |
| MFSA, 40 | 6 → 5 | 0 / 0 | 0,00000 | 0 / 0 |

Myco, el único de esos cuatro paneles con timsTOF identificado, ascendió a Rubiginosin A y Colpomenoic acid A. CIeaD perdió Methyl N-methylanthranilate y Regelidine. En las 294 listas con control Exp19 completo, la diferencia ponderada fue −0,00026. Para MFSA se reprodujeron las 40 listas de su control Full1 local más Exp19. La evaluación externa congeló primero candidatos y decisiones, comprobó paridad de puntuaciones nativas y comparó exactamente las listas basales. El entrenamiento del adaptador se cruzó con las identidades de evaluación. [Tres paneles](results.json) · [MFSA](mfsa/README.md) · [Trazas](prediction_freeze.json)

Al ocultar la energía de colisión en los mismos 210 productos, el adaptador obtuvo un coseno de 0,43716, frente a 0,43776 con la energía registrada. En 89 compuestos con dos energías distintas, usar la energía correcta mejoró el coseno en 0,00373 frente a intercambiarlas entre las dos adquisiciones del mismo compuesto. Los tres paneles externos y MFSA carecen de energía absoluta armonizada en las vistas evaluadas. [Ablación](energy_ablation.json) · [Metadatos](../research_wide/PUENTE_ENVEDA.md)

El ensayo condicional con distractores de igual fórmula fijó las estructuras de 210 consultas. 190 tienen al menos un rival y la lista combinada contiene 6.434 filas de candidatos distintas. Se incluye deliberadamente la respuesta conocida para medir discriminación estructural. [Protocolo del ensayo](ISOMEROS.md) · [Selección sellada](isomer_freeze.json)

Al completar las simulaciones, el adaptador de intensidades redujo los primeros puestos de **114 a 108 en 190** productos naturales. Ganó uno y perdió siete. El MRR@25 cayó de 0,70083 a 0,67362, con diferencia −0,02721 e IC por esqueleto [−0,04867, −0,00705]. Los aciertos top 25 pasaron de 185 a 184. La mejora de coseno del espectro verdadero coexistió con peor discriminación entre isómeros. El experimento se cierra sin envío. [Resultado retenido](isomer_results.json) · [Rangos pareados](isomer_pairs.csv)
