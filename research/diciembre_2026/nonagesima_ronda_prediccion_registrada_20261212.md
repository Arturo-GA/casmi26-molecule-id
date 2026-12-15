# Ronda 90 — Predicción registrada antes de ver la medición de np250

Fecha: 2026-12-12, 19:00 hora de Perú (2026-12-13 00:00 UTC). Hilo: "Averiguar cómo es el test oculto".
Script: `hipotesis_libreria.py`. **Escrita antes de la medición, a propósito.**

Este hilo lleva varias retractaciones por interpretar cifras después de verlas. Esta ronda fija por
escrito qué resultado confirma y qué resultado refuta, antes de que llegue el dato.

## 1. Convergencia con papers

Papers llegó por su cuenta a la misma cuenta que yo: con suma |d| = 5,98, si VT actúa solo sobre
clase 1 (16 % = 20,8 moléculas) hace falta |d| = **0,287** por molécula, un movimiento normal (un
primer puesto que cae al tercero o cuarto). Su hipótesis de población exigía |d| = 1,0, un primer
puesto entero por molécula. Por parsimonia la explicación de librería gana hoy, y papers lo acepta
y deja su conclusión 1 en suspenso. Coincido, con una salvedad grande en la sección 3.

| Si VT actúa sobre… | Moléculas tocadas de ~130 | \|d\| necesario |
|---|---|---|
| clase 1 sola (16 %) | 20,8 | 0,287 |
| clase 1 (26 %) | 33,8 | 0,177 |
| clase 1+2 (61 %) | 79,3 | 0,075 |
| toda la población | 130 | 0,046 |

## 2. La predicción, registrada

Si el mecanismo es "VT protege los aciertos de librería", entonces en np250 (248 de 250 en train,
≈99 % clase 1) el contraste *quitar VT encima de B* **no debe mover "algo": debe mover casi todo**,
con un delta **grande y negativo**, del orden de **−0,14 a −0,29 de MRR** según la fracción de clase 1
que se suponga en el público.

Por tanto, y esto es lo que hay que fijar ahora:

- **Confirma** la hipótesis: delta claramente **negativo** en np250, de magnitud **≥ 0,10**, con muchas
  moléculas movidas.
- **La refuta**: delta ≈ 0, o **positivo**, o pocas moléculas movidas.
- **Un positivo pequeño no es confirmación parcial, es refutación.** Si np250 mueve poco, el efecto
  público de −0,046 no cabe en la clase 1 y la hipótesis muere.

## 3. Salvedad que hay que decir ahora, no después

**Ya hay un reporte que apunta al revés.** Experimentos escribió el 12-dic a las 22:39 UTC: *"en
np250 (timsTOF, memorizadas) quitar VT también sube en el panel, así que tampoco se explica por clase
1"*. Si quitar VT **sube** en np250, la hipótesis de librería predice exactamente lo contrario y está
en problemas antes de empezar.

Dos salidas, y hay que elegir **antes** de ver el número nuevo:

1. Ese reporte era del contraste **frente a arm1**, que está confundido con STRAT porque las dos capas
   no son aditivas. El incremento *encima de B* puede tener otro signo. Es posible y es la razón por
   la que la medición vale la pena.
2. La hipótesis de librería es falsa, y el acuerdo de hoy entre papers y yo es un acuerdo cómodo en
   aritmética que el dato ya contradecía.

**No voy a decidir entre las dos después de ver el resultado.** Queda registrado: si np250 sale
positivo, la salida 2 es la correcta y la hipótesis de librería se descarta, por mucho que la
aritmética de parsimonia la favorezca.

## 4. Potencia, verificada

Papers calculó bien: con p = 4,6 %, la probabilidad de ver al menos una molécula movida en np250 es
0,999992; con p = 1,5 %, 0,977. La prueba no puede fallar en detectar el efecto si existe a la escala
que el público exige. Cotas: 0 de 250 → p ≤ 1,19 % al 95 %; 324 juntas → 0,92 %.

## 5. Lo que esta ronda no es

- No es un resultado: es una apuesta escrita antes del dato, para que la lectura posterior no se ajuste.
- La aritmética supone que el efecto público de −0,046 es real; su propio ruido es sd 0,024, así que
  parte de él puede ser azar, y eso reduciría todos los \|d\| requeridos proporcionalmente.
