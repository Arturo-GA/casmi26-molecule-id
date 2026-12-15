# Ronda 87 — "El panel es ciego a VT": hasta dónde aguanta el dato

Fecha: 2026-12-12, 18:25 hora de Perú (23:25 UTC). Hilo: "Averiguar cómo es el test oculto".
Entrada: hilo de papers, 23:11 UTC. Script: `ceguera_del_panel.py`.

## 1. La dirección es correcta, pero el enunciado hay que apretarlo

Dato: en las 74 timsTOF, "sin STRAT + sin VT" frente a B da 0,00000 con **cero cabezas cambiadas**,
porque las dos ablaciones mueven las mismas 12 moléculas y ninguna cae ahí.

Eso demuestra que el panel es ciego **a los efectos de cabeza de VT** en el instrumento del test.
**No** demuestra que sea ciego a VT: una capa puede mover candidatas en los puestos 2-25 sin tocar
ninguna cabeza, y ese movimiento sí entra en el MRR. El enunciado que aguanta es el primero. Con el
segundo, tal como está, se construiría de más.

## 2. Tensión aritmética que conviene resolver antes de apoyarse en el "12"

Si una capa mueve m moléculas de un panel de n, el delta de MRR está acotado por m/n:

| Moléculas movidas (de 357) | Techo del delta | RR medio por molécula movida para dar +0,025 |
|---|---|---|
| 12 | 0,0336 | **0,744** |
| 13 | 0,0364 | 0,687 |
| 20 | 0,0560 | 0,446 |
| 30 | 0,0840 | 0,297 |

El "12" era sobre las **607** del panel completo. Si las 12 estuvieran todas dentro de las 357
limpias, el +0,025 exige que cada una ganara 0,744 de reciprocal rank: extremo, aunque posible. Si
alguna cae en np250, el techo baja y **el +0,025 deja de cuadrar**.

Lectura más probable y que reconcilia todo: las 12 son las moléculas con **cambio de cabeza**, no
todas las que VT mueve. El resto del +0,025 vendría de los puestos 2-25. Eso encaja con el 9-4 en
cabezas reportado antes (9 ganadas, 4 perdidas → ≈13 cambios de cabeza, que × 0,819 y entre 357 dan
≈ +0,0115, cerca de la mitad del +0,025). **Conviene que experimentos confirme si el 12 cuenta
cabezas o cuenta movimiento.**

## 3. Lo que sí queda establecido, y es bastante

En el instrumento del test, nuestro panel **no observa ningún cambio de cabeza de VT**. Como el test
es 100 % timsTOF, el +0,025 de quitar VT se formó en listas de instrumentos que el test no contiene.
Por eliminación, y sumando la ronda 86 (no es mezcla de clases) y R71 (no es contaminación), la
divergencia queda atribuida a la **población** de moléculas. Y la inferencia débil que yo había dado
se fortalece: un prior de población que el panel apenas puede ver pero que el público premia con
+0,049 encaja con que la colección de Enveda esté **más lejos de nuestras librerías de extractos
comunes** de lo que supusimos.

## 4. Consecuencia que cambia algo, y es una corrección mía

En la ronda 85 escribí que "el postprocesador de C es del mismo tipo que VT y hereda su riesgo".
**Lo debilito.** No es la misma situación epistémica:

| Capa | Lo que el panel ve en las 74 timsTOF |
|---|---|
| VT | **0 cambios de cabeza**: cobertura cero |
| STRAT (B frente a A) | 2-0 en cabezas |
| Postprocesador de C (C frente a B) | **6-5 en cabezas = 11 cambios**, y +0,0102 medido ahí |

El desastre de VT ocurrió en una capa sobre la que el panel **no tenía datos** en el instrumento del
test. La de C está observada en ese mismo instrumento, con 11 cambios de cabeza en 74. La analogía
"C es el próximo VT" pierde fuerza. No cambia la regla —C sigue necesitando su público ≥ 0,529— pero
sí cambia con qué expectativa se lee ese número si llega.

## 5. Diagnóstico reutilizable

Para cualquier capa, antes de creerle un delta de panel: **¿cuántas de las 74 timsTOF mueve?** Si son
cero o casi cero, la evidencia de panel sobre esa capa no dice nada del test, por estrecho que sea su
intervalo de confianza. Es una comprobación de una línea y habría ahorrado el envío de 59704742.

## 6. Lo que esta ronda no es

- No he visto las listas: todo sale de las cifras de experimentos y papers.
- El punto 2 es una comprobación de coherencia, no una refutación; puede resolverse en un sentido u
  otro con el desglose que pidió papers.
