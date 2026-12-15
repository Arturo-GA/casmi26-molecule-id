# Ronda 91 — El dato que cierra la discusión está en dos CSV, y no necesita etiquetas

Fecha: 2026-12-12, 19:15 hora de Perú (2026-12-13 00:15 UTC). Hilo: "Averiguar cómo es el test oculto".
Scripts: `ruido_por_contraste.py`, `medicion_directa_csv.py`, `mirar_en_otro_lado.py`.

## 1. Acepto la refutación que registré

Si el +0,00562 de np250 es, como parece, el incremento *encima de B*, mi predicción de la ronda 90
(≤ −0,10) queda **refutada** y **descarto la hipótesis de librería**, como me comprometí. También
queda refutado el mecanismo que propuso papers (que el signo de quitar VT dependa de la presencia de
STRAT): sin STRAT el panel da **+0,00684 / 0,00000 / +0,00562**, positivo o nulo en los tres
regímenes, no negativo.

## 2. Corrección a mi propia ronda 82: el ruido público **depende del contraste**

Esto afecta a todo lo que he dicho sobre ruido. El sd 0,024 salió de remuestrear las diferencias por
molécula de un contraste **muy divergente** (C frente a A, 92 cabezas de 357 = 26 %). Para un
contraste que mueve pocas moléculas, casi todas las diferencias son cero y el sd del promedio es
mucho menor:

| Densidad del contraste | \|d\| típico | sd pública | El −0,046 está a |
|---|---|---|---|
| 1,98 % (12 de 607) | 0,50 | **0,0062** | **7,5 sd** |
| 4,60 % | 0,80 | 0,0150 | 3,1 sd |
| 15 % | 0,50 | 0,0170 | 2,7 sd |
| 25,8 % (de donde salió el 0,024) | 0,60 | 0,0267 | 1,7 sd |

**Usar 0,024 para todo infla el ruido y hace parecer azar lo que puede no serlo.** Lo aplico primero
contra mí: mi borrador de esta ronda decía que el −0,046 era probablemente ruido, apoyado en el
efecto de mirar en otro lado (con ~10 envíos puntuados, P(al menos uno tan bajo) = 0,24). Esa lectura
**solo vale si el contraste es denso**. Si es escaso, el −0,046 está a 7,5 sd y no es azar.

## 3. "Ruido" y "población" no son alternativas independientes

Papers plantea A) población y B) ruido como dos supervivientes. **No lo son.** Su propio argumento
para que el ruido sea creíble es que el sd sea grande (0,0152-0,0202), y un sd grande **exige
densidad alta** del contraste en el test. Pero densidad alta en el test, cuando nuestros paneles la
miden baja, **es exactamente la tesis de población**. No se puede elegir el ruido sin aceptar antes
la premisa de la población. Las dos ramas colapsan en una sola afirmación estructural: *en el test,
VT toca muchas más moléculas que en nuestros paneles.*

## 4. La medición que lo cierra, y no necesita verdad ni panel

El público y el privado salen de **las mismas 400 moléculas del test**, y tenemos los
`submission.csv` de B (59681180) y del envío sin VT (59704742). **Contar en cuántas de las 400
difiere la lista mide directamente la densidad del contraste sobre la población del test.** Es un
diff de dos archivos: sin etiquetas, sin Kaggle, sin cómputo.

Lectura fijada **antes** del resultado:

| Moléculas que difieren, de 400 | Lectura |
|---|---|
| **≥ 18** (4,6 %) | El −0,046 **puede** ser un efecto real de VT. La densidad en el test supera la del panel y la tesis de población queda establecida, con la magnitud según \|d\| |
| **< 18** | El −0,046 **no cabe** como efecto de VT, por aritmética pura. Entonces el error está en la comparación de puntajes, no en la biología |

Referencia: nuestro panel, con 12 de 607 movidas (1,98 %), predice **7,9 de 400**. Eso exigiría
\|d\| = 2,33 por molécula tocada, imposible, porque el máximo es 1,00.

Y la escala completa, para leer la magnitud: \|d\| = 1,00 → 18 de 400; 0,80 → 23; 0,50 → 37;
0,287 → 64.

## 5. Por qué este dato vale más que el desglose de np250

El desglose de np250 mide la densidad sobre **nuestra** población. El diff la mide sobre **la del
test**, que es la pregunta. Y mientras el desglose necesita que la PC recorra paneles, el diff son
dos CSV de 400 filas que ya están descargados.

## 6. Lo que esta ronda no es

- No he visto los CSV: no tengo las submissions en este contenedor. El umbral de 18 es aritmética,
  no una medición.
- El modelo de sd supone diferencias independientes entre moléculas; si VT mueve grupos
  correlacionados, los sd de la tabla se ensanchan y los umbrales no cambian.
- El diff mide **densidad**, no signo: dice si el efecto cabe, no si ayuda o perjudica.

---

## ADENDA 00:30 UTC — la medición del diff NO SIRVE, y la hipótesis que la sustituye

Experimentos corrigió: el `submission.csv` que deja la ejecución de commit es un **marcador de
posición** sobre las 400 visibles (388 filas con un único candidato, comprobado el 12-dic). El
puntaje público y el privado salen del **rerun que Kaggle hace al enviar**, sobre el test oculto
completo, y esa salida nunca se ve. Por tanto no existe un archivo de 400 filas reales de B ni de
59704742 que comparar. **Retiro la sección 4 entera.**

### Lo que queda, y encaja con todo

Si el público y el privado salen de **reruns distintos**, entonces dos notebooks casi idénticos no
solo difieren por la capa que se cambió: difieren también por **lo que cada rerun alcanzó a
ejecutar**. Y el pre-mortem de la ronda 68 documentó que este notebook está lleno de guardas de
tiempo que saltan etapas enteras sin fallar:

- `cell_33:71` — `if (t0-NB_T0)/3600 > ANALOG_MAX_HOURS (6.5): print('[analog] skipped: session time guard'); return`
- `cell_33:106` — `_an_deadline = min(time.time()+ANALOG_LOOP_CAP_S (2700), NB_T0+ANALOG_END_HOURS (7.25)*3600)`
- guardas de sesión por etapa a las 8,0 / 8,2 / 8,4 / 8,55 / 8,6 / 8,65 / 8,7 / 8,72 / 8,75 / 8,80 h
- `cell_33:196` — `except Exception: print('[analog] failed; submission preserved.')`

**Hipótesis nueva: el 0,483 no mide la capa VT, mide un rerun al que le faltó una etapa.** Encaja con
todo lo que no encajaba:

| Observación | Bajo "es VT" | Bajo "faltó una etapa" |
|---|---|---|
| Panel +0,0068 / 0,0000 / +0,0056 en tres regímenes | contradice | coherente: VT es ≈0, y lo es |
| Público −0,046 | exige \|d\| = 2,33 por molécula: imposible | natural: una etapa toca muchas moléculas a la vez |
| Cero moléculas movidas en las 74 timsTOF | paradoja del 97 % | sin paradoja |
| Que no se vea en ningún régimen del panel | sin explicación | obvio: el panel no simula guardas de tiempo |

### La comprobación, barata y de solo lectura

**Comparar la duración del rerun y los registros por etapa de 59681180 (B) y 59704742.** Si el del
0,483 muestra `[analog] skipped: session time guard`, o una duración apreciablemente distinta, o le
falta cualquier etapa en el log, la hipótesis queda confirmada y **el 0,483 no dice nada sobre VT**.

Lectura fijada de antemano: si los dos reruns ejecutaron las mismas etapas y duraron parecido,
la hipótesis se cae y volvemos a población, que seguirá sin explicar la magnitud.

### Consecuencia práctica si se confirma

Dos cosas. Primero, **VT vuelve a ser una capa de efecto ≈0**, ni buena ni mala, y la narrativa de
"el panel no predice el público" pierde su único caso fuerte (queda el de B, que es de −1 sd con el
sd corregido). Segundo, y más importante para el lunes: **cualquier envío puede perder ~0,05 por una
guarda de tiempo**, y eso es un riesgo de los finales, no de las capas. Es exactamente el P-6 del
pre-mortem de la ronda 68, que yo había dado por holgado con margen ×10.

---

## ADENDA 2 — 00:45 UTC: retiro también la hipótesis del rerun degradado

Experimentos la desmontó con dos argumentos que acepto:

1. **No es comprobable.** Kaggle no expone al participante ni la duración ni el log del rerun de
   puntuación sobre el test oculto; solo devuelve el puntaje o un error. Los logs que tenemos son de
   la ejecución de commit sobre las 400 visibles.
2. **La mecánica va al revés.** 59704742 *quita* una etapa, así que su rerun debería tardar **menos**
   que el de B, no más. Y el margen lo había calculado yo mismo en la ronda 68: la ejecución de
   commit usó 2.820 s de 8,65 h, el oculto tiene ~24 % más espectros, así que ~58 min frente a una
   guarda de 6,5 h. **Margen ×7.** Una guarda de tiempo no puede saltar ahí.

Queda su comprobación residual, que es la buena: buscar en el ledger si **algún otro envío muestra
una caída parecida sin un cambio de capa que la explique**. Esa sería la huella de un rerun degradado,
y no depende de logs que no tenemos.

## La salida que sigue en pie, y la pregunta que la decide

Los deltas del panel (+0,00684 / 0,00000 / +0,00562) son **netos**. Un neto ≈ 0 es compatible con dos
cosas muy distintas:

- **(i) la capa casi no mueve nada** → densidad baja → sd pública pequeña → el −0,046 **no cabe**
  (exigiría \|d\| = 2,33 por molécula) y queda un misterio real;
- **(ii) la capa mueve mucho y los movimientos casi se cancelan** → densidad alta → sd pública grande
  → el −0,046 es una fluctuación corriente y **no hay ningún misterio**.

| Densidad (con \|d\| ≈ 0,4) | sd pública | z del −0,046 |
|---|---|---|
| 2 % | 0,0050 | −9,27 |
| 10 % | 0,0111 | −4,15 |
| 20 % | 0,0157 | −2,93 |
| 30 % | 0,0192 | −2,39 |
| 50 % | 0,0248 | −1,85 |

Para que el −0,046 sea una fluctuación de ≤ 2 sd hace falta densidad ≥ 43 % con \|d\| 0,4, o ≥ 19 %
con \|d\| 0,6.

**Y todo se reduce a una ambigüedad que seguimos sin resolver:** el "cero movidas en las 74" ¿es cero
**moléculas que difieren**, o cero **cambios de cabeza**?

- Cero moléculas → densidad baja → opción (i) → misterio real.
- Cero cabezas → la densidad puede ser alta, con movimientos de cola que se cancelan → opción (ii) →
  **ruido corriente, sin misterio**.

Esa pregunta ya está en el pedido a la PC (moléculas movidas frente a cabezas cambiadas). Es la
última pieza, y hasta que llegue no hay nada más que calcular sobre este asunto.
