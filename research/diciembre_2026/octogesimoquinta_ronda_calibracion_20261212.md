# Ronda 85 — La calibración panel→público, y qué cambia de la regla

Fecha: 2026-12-12, 17:48 hora de Perú (22:48 UTC). Hilo: "Averiguar cómo es el test oculto".
Script: `calibracion_panel_publico.py`. Dato de entrada: hilo de experimentos, 22:39 UTC.

## 1. Lo que dicen los dos puntos

| Capa | Panel | Público | z frente a cero |
|---|---|---|---|
| sin VT (59704742) | +0,025 limpias / +0,010 / +0,036 | 0,483 vs 0,532 = **−0,049** | **−2,04** |
| sin STRAT (B, 59681180) | +0,019 | 0,529 vs 0,532 = **−0,003** | −0,12 |

Sesgo aparente: panel medio +0,0220, público medio −0,0260, **sesgo −0,048**. Con n = 2 el intervalo
no significa nada; lo único firme es el **signo, 2 de 2 negativo**.

Matiz que hay que decir: de los dos puntos, **solo uno es sólido**. El sin-VT está a 2,04 sd del
cero, eso es real. El sin-STRAT (−0,003) es indistinguible de cero con sd 0,024: no es un caso de
inversión, es un caso de "el panel decía +0,019 y el público no lo ve". Así que lo demostrado es
*un* caso de inversión fuerte y *un* caso de sobreestimación. Suficiente para no fiarse del panel,
no suficiente para calcular un factor de corrección.

Y el −0,049 del sin-VT no es solo "el panel exagera": cae fuera del ruido público y fuera del IC del
panel a la vez. Eso apunta a un mecanismo distinto, no a un factor de escala. La capa VT depende de
la población de extractos; **el postprocesador de C es del mismo tipo** (calibrado sobre una
librería externa, GNPS). C hereda ese riesgo.

## 2. Retiro mi enmienda de la ronda 84

Ayer propuse bajar el corte del filtro a **0,522** porque la previa sobre C−B se inclinaba a
positivo. Con esta calibración esa previa ya no es positiva, y el umbral óptimo se mueve **hacia
arriba**, no hacia abajo:

| Previa C−B | corte óptimo (público de B = 0,529) |
|---|---|
| +0,0070 (panel reponderado) | 0,5245 |
| 0,0000 | **0,5290** |
| −0,0150 | 0,5386 |
| −0,0250 | 0,5450 |

**Propongo quedarse en 0,529 exacto**, el corte original de experimentos, y decir claramente que con
la calibración de hoy ese corte está del lado **optimista**: si se creyera el sesgo de −0,048, habría
que exigirle a C más de 0,545. No lo propongo porque son dos puntos y uno solo es sólido.

## 3. Lo que sí cambia: por qué A + B deja de ser "la rama de respaldo"

Si el panel falló la calibración en los dos casos que tenemos, el criterio de selección debería
degradar a lo único medido sobre la población real: **los dos públicos más altos**. Y eso da
**A (0,532) + B (0,529)** directamente, sin usar el panel para nada.

Es el mismo resultado que la regla acordada, pero por un motivo mucho más firme. Conviene decírselo
así a Arturo: A + B no es "lo que queda si C no llega", es **la pareja que eligen los dos públicos
más altos**, y C solo la desplaza si su propio público la supera.

## 4. Regla, sin cambios de fondo

1. Primera final: **A (59637501)**, público 0,532.
2. Segunda final: **B (59681180)**, público 0,529.
3. **C desplaza a B solo si** llega a envío puntuado, pasa `validar_envio.py` y su público es
   **≥ 0,529**. Retiro el 0,522.
4. Nunca C + B.

## 5. Lo que esta ronda no es

- No es una calibración utilizable: dos puntos, uno sólido. No he estimado ningún factor de corrección
  y no recomiendo aplicar ninguno a los deltas de panel.
- No invalida el panel como herramienta de desarrollo; dice que **no traduce a puntaje público** y que
  las capas dependientes de población son las que más se desvían.

---

## ADENDA 22:55 UTC — el punto 3 queda RETIRADO

Experimentos corrigió el dato: **los dos públicos más altos no son A y B**. Hay dos envíos en 0,532
(59637501 y 59637508 `tail_only`) y varios en 0,531 (p. ej. 59724575 "VT en todas"). Ordenado por
público, la pareja sería 59637501 + 59637508. Mi reencuadre de la sección 3 era **falso** y lo retiro.

El 508 se descarta por panel (−0,014 en limpias, IC [−0,026, −0,002], 4-13 en cabezas) y porque es
arm1 **sin la cabeza FRNet**. Dos apoyos que añado a ese descarte:

1. **El sesgo medido juega a favor de descartarlo.** Las dos fallas de calibración son
   panel-positivo → público negativo o nulo: el panel **sobreestima ganancias**. Un panel que infla
   ganancias, si acaso, suaviza lo malo, así que el −0,014 del 508 es más probable que sea un suelo
   que un techo. Usar el panel para descartar un negativo es más defendible que usarlo para adoptar
   un positivo.
2. **Un casi duplicado de A no aporta nada al segundo puesto.** Con máximo de dos finales, el
   segundo puesto vale `E[(X − A)⁺]`. El 508 es una ablación de A: si A falla, falla igual. B sí
   tiene probabilidad real de quedar por encima.

**Salvedad que queda en el expediente:** con B en 0,529 y varios envíos en 0,531, el segundo puesto
es la parte de la regla con menos respaldo, y lo sostiene el panel justo después de fallar dos
calibraciones. Lo que salva el argumento es que su evidencia es del tipo menos vulnerable: "no
pierde ninguna cabeza" (7-0 en limpias, 2-0 en timsTOF) es una afirmación sobre **no empeorar**, no
sobre el tamaño de una ganancia, y es la ganancia lo que vimos evaporarse.

**Encuadre final acordado:** A por ser el mejor público; B como segunda por un argumento estructural
(solo cambia STRAT, no pierde cabezas, y su público queda dentro del ruido de A); C desplaza a B
solo si su propio público es ≥ 0,529.
