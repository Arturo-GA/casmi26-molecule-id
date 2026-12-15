# CASMI 2026, ronda 19: el modelo de riesgo del privado, con números (12-dic-2026, ~07:20 UTC / 02:20 Perú)

`decision_medalla_20261210.md` sacó la conclusión correcta a mano alzada. Esta ronda la pone en números para que la elección de los dos envíos finales no dependa de la intuición. La simulación es propia, en CPU, con los datos ya medidos por el proyecto; el guion está en `riesgo_privado_sim.py`, en esta carpeta.

**[dato]** = medido por el proyecto o leído en la fuente; **[inferencia]** = modelo propio.

---

## 1. Entradas

- **[dato]** Privado = 69 % del test. Con ~400 moléculas, **275 moléculas** deciden el resultado.
- **[dato]** 1.207 equipos en exactamente 0,531 y 276 por encima, sobre 7.205 equipos (tablero del 9-dic). Los empates se ordenan por fecha de envío.
- **[dato]** Las copias literales del notebook público tendrán **el mismo puntaje privado** que nosotros si no cambiamos nada. Quedarnos en la base = sin medalla.
- **[dato]** En los replays de 0,531, 4 de 294 respuestas correctas están en los puestos 23-25 (1,4 %).
- **[dato]** EXP93: "Exp19 solo cola" da +0,0003 con probabilidad de negativo = 0 en los 357 del panel.
- **[dato]** Un cambio de primer puesto mueve ±0,0018 por molécula en el privado; Exp64 perdió ~2 primeros puestos netos de ~125 en el público.

---

## 2. Resultado 1: una capa de solo cola tiene el signo garantizado, y eso lo decide todo

**[inferencia]** Si la inserción es estrictamente en la cola y nunca desplaza una respuesta que ya estaba en los puestos 23-25, entonces **Δ ≥ 0 por construcción**: no hay forma de perder. El único riesgo es que Δ = 0, es decir que ningún rescate caiga en las 275 del privado. Con una tasa de rescate *r* medida en panel:

| Tasa de rescate medida | Rescates esperados en 275 | P(Δ > 0) | Δ medio |
|---|---|---|---|
| 1 por 294 | 0,94 | **0,61** | +0,00014 |
| 2 por 294 | 1,87 | **0,85** | +0,00027 |
| 4 por 294 | 3,74 | **0,98** | +0,00054 |
| 6 por 294 | 5,61 | **1,00** | +0,00082 |

**[inferencia] Consecuencia operativa, y es la más útil de la ronda:** la probabilidad de ganar **no depende del tamaño del efecto, depende del número de fuentes independientes de rescate de cola que juntemos**. Pasar de 2 a 4 rescates por 294 sube P(Δ>0) de 0,85 a 0,98. Por eso tiene sentido sumar a la cola *todas* las fuentes sin pérdidas que existan, aunque cada una valga tres diezmilésimas: Exp19 cola, la reserva de fusión de Engine 2, y lo que salga de P-1 (HSQC-Atlas, ronda 16). No es acumular ganancia, es acumular billetes.

---

## 3. Resultado 2: un cambio de cabeza es casi una moneda al aire, y no se puede calibrar con lo que tenemos

**[inferencia]** Modelando victorias y derrotas de cabeza como Poisson y cada evento como ±0,6 de MRR:

| Victorias / derrotas por 294 | P(Δ > 0) | P(Δ < 0) | Δ medio | sd de Δ |
|---|---|---|---|---|
| 2 / 2 | 0,40 | 0,39 | +0,00006 | 0,0042 |
| 3 / 2 | 0,57 | 0,25 | +0,0020 | 0,0047 |
| 2 / 3 | 0,24 | 0,58 | −0,0021 | 0,0047 |
| 4 / 3 | 0,57 | 0,29 | +0,0021 | 0,0056 |

**[inferencia]** Dos cosas que saltan a la vista. Primera: incluso con una ventaja neta real de 1 victoria por 294, P(Δ>0) apenas llega a 0,57. Segunda: la **sd de Δ es diez veces el Δ medio de una capa de cola**, así que un cambio de cabeza puede tapar por completo la ganancia segura si van en el mismo envío. Por eso la cola y la cabeza **tienen que ir en envíos separados**, que es justo lo que propuso el informe del 10-dic. Esta tabla es la razón cuantitativa.

Y lo más importante: para distinguir 3/2 de 2/3 con los paneles haría falta un número de eventos que no tenemos. Con ~25 eventos observados, el intervalo de confianza cubre las dos filas. **No podemos saber el signo de un cambio de cabeza.** Lo honesto es tratarlo como la apuesta de techo, no como la mejora.

---

## 4. Resultado 3: dos finales y Kaggle toma la mejor

**[dato]** Kaggle puntúa el privado con la mejor de las dos elegidas, y **[dato, de segunda mano]** según Marco Pereira el anfitrión dijo el 22-nov que descalificar una final no arrastra a la otra.

**[inferencia]** Si las dos apuestas son aproximadamente independientes:

| Envío seguro | Envío de techo | P(al menos uno supera al bloque) |
|---|---|---|
| 0,85 | 0,40 | **0,91** |
| 0,85 | — (dos veces lo mismo) | 0,85 |
| 0,95 | 0,40 | **0,97** |
| 0,60 | 0,40 | 0,76 |

La lectura: **el envío seguro es el que carga con casi toda la probabilidad**, y mejorarlo de 0,85 a 0,95 (juntando más fuentes de cola) vale más que cualquier cosa que se le haga al de techo. El de techo aporta 6 puntos porcentuales.

---

## 5. Resultado 4: el ruido del privado es enorme en absoluto y pequeño en la diferencia

**[inferencia]** Modelando el MRR por molécula con la distribución de aciertos del 0,531 (media 0,513, sd 0,462 por molécula):

- **sd del MRR privado absoluto = 0,028.** Es casi dos tercios de la distancia entre la plata (0,533) y el oro visible (0,575). Un equipo puede subir o bajar 0,03 solo por qué moléculas cayeron en el privado.
- Pero entre **dos envíos casi iguales**, el ruido solo entra por las moléculas donde difieren:

| Moléculas en que difieren | sd de la diferencia |
|---|---|
| 1 | 0,0017 |
| 2 | 0,0024 |
| 5 | 0,0038 |
| 10 | 0,0053 |
| 50 | 0,0119 |

**[inferencia]** Esto formaliza por qué el bloque de 1.207 equipos es el que manda: todos tienen predicciones idénticas, su diferencia es exactamente 0 y el desempate es la fecha. Nosotros contra el bloque no competimos en ruido: competimos en las pocas moléculas donde nos diferenciamos. **Cuanto menos cambiemos, menos ruido añadimos, y si lo poco que cambiamos tiene signo garantizado, ganamos casi seguro.** Esa es la estrategia completa, y es contraintuitiva: la disciplina de cambiar poco no es cobardía, es la forma de maximizar la probabilidad.

---

## 6. Qué puesto da eso

**[dato]** Umbrales de medalla con más de 1.000 equipos: bronce 10 % (≈ puesto 720 con 7.205 equipos), plata 5 % (≈ 360), oro 10 + 0,2 % (≈ 24).

**[inferencia]** Si superamos el bloque por cualquier margen y los 276 de arriba se quedan arriba, caemos alrededor del **puesto 277**, dentro de plata. Pero hay que descontar dos cosas, y por eso no prometo plata:
1. Equipos hoy por debajo de 0,531 con pipelines genuinamente distintos pueden saltarnos: la sd de la diferencia entre dos envíos que difieren en 100 moléculas es ~0,017, más que el margen con el que superaríamos al bloque.
2. El número de equipos crece hasta el cierre, lo que mueve los umbrales.

**Estimación honesta: entre el puesto 250 y el 400, es decir la frontera plata-bronce**, con la medalla casi asegurada si Δ > 0 y ninguna si Δ = 0.

---

## 7. Lo que esto cambia en lo que queda

1. **La prioridad número uno es subir P(Δ>0) del envío seguro de 0,85 a 0,95**, y la única forma es sumar fuentes de rescate de cola independientes y sin pérdidas. Ahí entran Exp19 cola, la reserva de Engine 2 y P-1.
2. **Ningún cambio de cabeza en el envío seguro.** La tabla de la sección 3 dice que su sd tapa la ganancia.
3. **Verificar la condición estructural**, que es la que sostiene todo: que la inserción en cola **nunca** desplace una respuesta que ya estaba en 23-25. En los replays eso pasa en 4 de 294 listas; el código tiene que saltarse esas listas, no promediar sobre ellas. Si la inserción desplaza, Δ deja de tener signo garantizado y toda la sección 2 se cae.
4. **No gastar envíos para medir.** Ningún envío al público puede distinguir +0,0003 de 0: el público son ~125 moléculas y el ruido de un cambio así es mayor que el efecto.

## Límites del modelo

Todo lo de las secciones 2 a 5 es **[inferencia]**: supone que las tasas de rescate medidas en los paneles transfieren al privado, y los paneles son de estándares y extractos, con casi nada de clase 3. Si el privado está cargado de clase 3, las tasas de rescate bajan y P(Δ>0) con ellas; esa es la objeción del informe del 10-dic y sigue en pie. Lo que no depende de ninguna suposición es que **una inserción de cola que no desplaza nada no puede perder**, y eso es lo que hace a esta estrategia robusta a equivocarse sobre la composición del test.
