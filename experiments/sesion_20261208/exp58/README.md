# Interacción de las dos señales de cabeza

La unión primaria **igualó a Exp49 y quedó por debajo de FRNet** en las 294 listas de Exp19. Nunca mejoró la posición de una identidad frente a ambos brazos por separado. El universo top 25 se conservó en cada consulta. El ensayo es retrospectivo y reutiliza los paneles que motivaron elegir los dos canales. Los ganadores de Exp49 se reconstruyeron de sus features ciegas, se congelaron antes del cruce y coincidieron exactamente con los ganadores publicados. [Protocolo](PROTOCOL.md) · [Sello ciego](freeze.json) · [Resultados y familias](results.json)

| Política | ΔMRR Rypar | CIeaD | Myco | Total 294 | Primeros ganados / perdidos |
| --- | ---: | ---: | ---: | ---: | ---: |
| FRNet solo | 0 | +0,01417 | +0,01307 | +0,01190 | 10 / 5 |
| Exp49 solo | 0 | +0,01000 | +0,01307 | +0,00907 | 5 / 0 |
| Unión, abstención en conflicto | 0 | +0,01000 | +0,01307 | +0,00907 | 9 / 5 |
| Unión, prioridad FRNet | 0 | +0,01667 | +0,01307 | +0,01361 | 11 / 5 |
| Unión con donante FRNet | 0 | +0,00917 | +0,00327 | +0,00680 | 8 / 5 |
| Unión con veto global | 0 | +0,00750 | +0,01307 | +0,00737 | 8 / 5 |
| Unión con DreaMS + forward | 0 | +0,00750 | +0,01307 | +0,00737 | 8 / 5 |

Los dos conflictos, Lobetyolinin y Obovatol, estaban en CIeaD. FRNet real y su donante ya acertaban ambos. Abstenerse en los dos conflictos sacrifica esos primeros puestos y recupera Ebeiedinone, un aporte exclusivo de Exp49 frente a FRNet. Frente a Exp49, la unión primaria suma cuatro primeros y pierde cinco, con saldo exacto de MRR cero. La prioridad FRNet conserva los dos conflictos correctos y suma Ebeiedinone. Su incremento sobre FRNet es +0,00170 y viene de CIeaD. Myco conserva el mismo MRR que ambos brazos solos. No se replicó una mejora incremental en dos fuentes.

En la unión primaria mejoraron siete familias genéricas y empeoraron tres de las 173. El IC 95 % por remuestreo de familias fue [−0,00249, +0,02211] frente a Exp19, [−0,01104, +0,00383] frente a FRNet, y [−0,00993, +0,01119] frente a Exp49. El contraste real menos donante fue +0,00227, con IC [−0,00597, +0,01071]. MFSA conservó sus 11 primeros y 26 aciertos sobre 40 en el control local Full1 + Exp19. FRNet y Exp49 portátil propusieron cambios en tres consultas distintas, sin efecto de MRR. [Rangos y composición por familia](results.json)

```powershell
python -B exp58/freeze.py
python -B exp58/evaluate.py
```
