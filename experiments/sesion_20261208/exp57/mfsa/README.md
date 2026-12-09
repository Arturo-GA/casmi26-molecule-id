# Exp57 en MFSA

Se aplicaron en CPU los dos modelos de intensidad congelados de Exp57, el aprendido con espectros originales y el aprendido con los objetivos de intensidad barajados. Se conservaron los perfiles originales de ICEBERG, ISDB y el consenso cabeza y cola de Exp19. Antes de cargar los regresores se reprodujeron las **40 listas Full1 local + Exp19** de Exp49 y cada score nativo por conectividad, con diferencia máxima de cero. El cruce posterior no detectó coincidencias directas de entrenamiento por clave cruda ni oficial. [Paridad nativa](native_parity.json) · [Sellado ciego](blind_freeze.json)

De 40 consultas protonadas, **22 tenían ventanas completas**, sin ventanas incompletas. Las otras 18 tenían vista positiva, pero carecían de padres con espectro elegible en la ventana. Se puntuaron 760 filas candidatas sobre 30 vistas, todas con el campo de energía de colisión ausente en el parquet. Se usó el tratamiento de energía faltante del modelo original. Las 40 consultas se conservaron como denominador final.

| Brazo | Listas cambiadas | Top 1 / top 25 final | ΔMRR final | Top 1 / top 5 / top 25 forward | MRR forward sobre 40 |
| --- | ---: | ---: | ---: | ---: | ---: |
| ICEBERG nativo | 0 | 11 / 26 | 0 | 6 / 9 / 13 | 0,18731 |
| Intensidad adaptada | 0 | 11 / 26 | 0 | 5 / 10 / 13 | 0,17819 |
| Control barajado | 1 | 11 / 26 | 0 | 6 / 9 / 13 | 0,18431 |

Ningún brazo produjo rescates, expulsiones ni ganancias o pérdidas de primer puesto en las listas finales. El forward contenía 17 verdades. Con el modelo adaptado, seis mejoraron de rango y dos empeoraron. Wikstroelide F pasó del primer al segundo puesto forward. El resultado se refiere al control local Full1 + Exp19 de MFSA. [Evaluación por identidad](results.json)

```powershell
python -B exp57/mfsa/mfsa_transfer.py
python -B exp57/mfsa/evaluate.py
```
