# El premio del puesto 2 no se puede cobrar con las features que ya tenemos

**12-dic-2026 · medición en CPU, 0 envíos, 0 GPU · `exp102/s3.py`, salida en `exp102/s3.log`**

## Por qué valía la pena intentarlo

De las 607 del panel, **69 verdades están en el puesto 2** y **335 ya están correctas en el puesto 1**.
Ganar todo el puesto 2 valdría **+0,057**; para el bronce basta **+0,001**, o sea **acertar 2 de esas 69**.
Pero cada cabeza correcta vale 0,00165, así que romper tres cuesta 0,0049, cinco veces el milésimo que
nos separa del bronce. Una regla de intercambio solo sirve si es **precisa**, no si es ingeniosa.

## Lo que se probó

Pares (candidata del puesto 1 final, candidata del puesto 2 final) para **529 de las 607** moléculas (las
78 restantes no tienen las dos candidatas en la tabla de evidencia). De esos pares: **67 con la verdad en
el 2**, 298 con la verdad en el 1, 164 con la verdad en ninguno de los dos.

Features, todas ya existentes en la evidencia del replay, nada entrenado de nuevo: `library_max`, `ice`,
`gl`, `proxy_gl`, `neural_score`, `neural_cos`, `neural_fp`, `neural_std`, y el número de canales
(`main`, `prefusion`, `engine2`, `pubchem`, `baseline`) que prefieren la candidata del puesto 2.

Protocolo: el panel se parte en dos mitades estratificadas por grupo, **las reglas se eligen en la mitad
A y la mejor se mide en la mitad B**, que nunca ha visto.

## El resultado

**El acuerdo entre canales no dice casi nada** sobre si el puesto 2 le gana al 1:

| Canales que prefieren el puesto 2 | Verdad en el 2 | Verdad en el 1 | Ninguno | Precisión |
|---|---|---|---|---|
| 0 | 21 | 178 | 61 | 0,11 |
| 1 | 14 | 71 | 47 | 0,16 |
| 2 | 20 | 39 | 31 | 0,34 |
| 3 | 7 | 8 | 14 | 0,47 |
| 4 | 5 | 2 | 11 | 0,71 |

Incluso con **cuatro de los cinco canales** a favor del puesto 2, solo hay **7 casos decididos** (5 aciertos,
2 fallos). Y con tres canales a favor la precisión es **0,47**, peor que una moneda.

Las mejores reglas de la mitad A disparan sobre **1 a 3 moléculas**: eso es ruido, no una regla. La
elegida (`prefer2>=2 & d_neural_score>1,0 & a_library_max<0,3`) al medirse en la mitad B **dispara en 3
moléculas, acierta 0 y falla 1**: precisión 0,00, intercambios netos **−1**, efecto **−0,00188**.

**Veredicto: FALLA el umbral** de precisión ≥ 70 % y ≥ 4 intercambios netos positivos.

## La única cosa que se parecía a señal, y por qué no la mando

La celda de 4 canales a favor da 5 aciertos contra 2 fallos en todo el panel: netos +3, o sea **+0,0025**.
Pero ese corte se elige mirando la misma tabla con la que se mide, y 5 contra 2 no es significativo
(binomial p ≈ 0,23). Es exactamente la forma de error que nos costó 0,001 a 0,003 en el tablero tres
veces.

## La razón de fondo

Estas features **son las que la fusión ya usa para decidir el puesto 1**. Cualquier regla construida sobre
ellas vuelve a litigar una decisión que la pila ya optimizó con más información. Cobrar el puesto 2
exigiría evidencia **nueva** (otro experimento, otro espectro, otro scorer), no otra combinación de la que
ya está dentro.

## Reproducir

```powershell
cd C:\Users\MSI\Documents\KAGGLE\CASMI\exp102
& 'C:\Users\MSI\Documents\Codex\Proyectos\casmi26-molecule-id\.venv\Scripts\python.exe' -B -I -W ignore s3.py
```
