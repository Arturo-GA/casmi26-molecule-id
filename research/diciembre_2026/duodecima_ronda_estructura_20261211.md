# CASMI 2026, duodécima ronda: estructura de las etapas sobre la base sin STRAT (11-dic-2026, ~21:30 UTC)

Pedido de Arturo: línea nueva sobre cambiar, quitar o reordenar etapas, usando la base sin STRAT. No repite las siete reversiones de perillas del hilo de experimentos (C2, Iter17, KEEP1 de e160, vecinos y puestos de análogos, AGREE_W, guardas de biblioteca).

**Datos:** solo las 294 réplicas (Rypar 43, CIeaD 200, Myco 51), que son las que tienen snapshots en el repositorio (rama `exp/sesion-8-dic`). NP-250 y el holdout de 63 están en la PC y quedan para el hilo de experimentos.

**Base de todas las comparaciones:** el 0,531 sin STRAT, reconstruido como en P-1 (`submission_pre_strat` con la C2 reaplicada). MRR 0,4265.

Scripts: [estructura_etapas/](estructura_etapas/) (`s1.py` a `s4b.py`).

## 1. Hallazgo estructural: desde la celda 14, ninguna etapa cambia qué moléculas hay en la lista (dato, S-3)

| Snapshot | Verdad en el top-25 | Primeros puestos |
|---|---:|---:|
| antes de mass_lead (entrada de la cadena) | 222 / 294 | 82 |
| cada etapa hasta `before_vt` | 222 (0 entran, 0 salen) | 84 → 82 |
| VT + acuerdo | 222 (2 entran, 2 salen) | 80 |
| después de e160 | 222 | 87 |

- Toda la cadena posterior a la recuperación (N-1c, D-L1, dual-sync, APEX_EXTLIB, P5tail, FR3-25, APRIOR, UNIQ, NPX/NPF, E180X, VT, e160) solo **permuta un conjunto fijo de 25**.
- Las 72 verdades ausentes no las trae ninguna etapa. Ningún cambio de orden ni de reordenamiento puede pasar de 222/294 (MRR máximo teórico 0,755).
- **Consecuencia:** la pregunta estructural se reduce a cuál es la mejor permutación de esas 25, y quién decide cada parte.

## 2. Qué etapa ordena mejor los puestos 2–25 (dato, S-1)

Con el líder y la pertenencia fijos, reordené los puestos 2–25 según el rango que tenía cada candidata en un snapshot anterior.

| Orden tomado de | ΔMRR frente a la base | IC95 % |
|---|---:|---|
| entrada de la cadena | −0,0107 | [−0,021; −0,001] |
| antes de FR3-25 | −0,0063 | [−0,016; +0,004] |
| **antes de APRIOR** | **−0,0008** | [−0,009; +0,008] |
| antes de NPX | −0,0087 | [−0,016; −0,002] |
| antes de VT | −0,0087 | [−0,016; −0,002] |
| después de VT y acuerdo | −0,0342 | [−0,043; −0,026] |
| Borda de todos los snapshots | −0,0010 | [−0,009; +0,007] |

**Lectura:**
- El orden final (e160) es el mejor de los disponibles, pero casi empata con el que había antes de APRIOR.
- APRIOR, UNIQ, NPX y VT degradan el orden, y e160 lo repara.
- **Quitar APRIOR, NPX o VT solo para mejorar el orden de los puestos 2–25 probablemente no sume nada.** La medida de primer orden de P-2 (APRIOR+UNIQ −0,008 en 294) se borra después en e160. Esto es una interacción entre etapas: el efecto aislado no es el efecto final. Recomiendo no gastar pod en quitar esas etapas por separado.

## 3. Bloque de misma fórmula que el líder (dato, S-2)

Cuando la verdad no está primera, en 134 de 134 casos tiene la fórmula del líder.

Probé subir a los puestos 2–k todas las candidatas con esa fórmula, conservando su orden relativo:

- Resultado: +0,0007 [0,000; 0,002], 3 suben y 0 bajan.
- Solo 72 listas mezclan fórmulas, así que el pipeline ya lo hace casi siempre.
- Es sin pérdidas, pero muy pequeño. Puede ir como rasgo (ver 4) y no como etapa.

## 4. Reemplazo estructural: un solo reordenador aprendido sobre los rangos de todas las etapas (dato, S-4)

**Idea:** en vez de encadenar etapas ajustadas a mano contra el público, cada una mirando solo la salida de la anterior, usar los snapshots que el notebook **ya escribe** como columnas. Para cada candidata, el rango que le dio cada etapa, más el rango final y la bandera de misma fórmula que el líder. Un modelo lineal aprende cuánto creerle a cada etapa.

- **Modelo:** regresión logística puntual (15 rasgos).
- **Validación:** dejando fuera un panel cada vez, se entrena en dos y se evalúa en el tercero.
- **Control:** misma pipeline con la etiqueta puesta en una candidata al azar.

| Brazo | ΔMRR (fuera de panel) | IC95 % | Primeros +/− | Rypar / CIeaD / Myco |
|---|---:|---|---|---|
| 15 rasgos, libre (puede mover el líder), C = 1 | **+0,0162** | [+0,008; +0,026] | +3/−0 | +0,017 / +0,021 / −0,005 |
| 15 rasgos, KEEP1, C = 1 | +0,0105 | [+0,003; +0,018] | 0/0 | +0,001 / +0,016 / −0,005 |
| 3 rasgos (antes de APRIOR + final + fórmula), libre | +0,0083 | [+0,003; +0,015] | +1/−0 | +0,008 / +0,011 / −0,002 |
| 15 rasgos, libre, C = 0,1 | +0,0113 | [+0,003; +0,020] | +2/−0 | |
| 15 rasgos, libre, C = 0,01 | −0,0093 | [−0,025; +0,007] | +5/−10 | |
| Control (etiqueta al azar) | −0,17 / −0,08 | | +3/−53 | |

**Lectura:**
- Hay señal real fuera de panel, del mismo tamaño que H-3b (+0,0155) y con el control muy negativo.
- La señal más simple es: **"creerle al orden previo a APRIOR, pero no del todo"**. El coeficiente más grande es el de `pre_aprior`.
- **Debilidades:**
  - Myco sale negativo en todos los brazos (−0,002 a −0,005).
  - Es sensible a la regularización: con C = 0,01 se vuelve negativo.
  - CIeaD aporta 200 de las 294 consultas y domina el ajuste.
  - Faltan NP-250 (el único panel del dominio de Enveda) y el holdout de 63.
- **Ventaja práctica:** corre en CPU sobre los `submission_pre_*.csv` que el notebook ya deja en `/kaggle/working`. Sería una celda final, como STRAT o el prior, sin GPU.

## 5. Propuestas al hilo de experimentos

**E-1. Reordenador de etapas, validado en las dos direcciones (CPU, 1–2 h).**
- **Cómo:** el script `s4.py` sobre los snapshots de las 294, de NP-250 (`exp92/np_out`) y del holdout de 63 (`exp87/p63_out`), con la base sin STRAT de P-1.
- **Brazos:**
  - (a) 3 rasgos (`pre_aprior`, final, misma fórmula);
  - (b) 15 rasgos, C = 1;
  - (c) (b) más la popularidad (z dentro de la lista) como rasgo. Este brazo sustituye a H-3b; no se aplica encima.
- **Entrenar y evaluar:**
  1. Entrenar en 294 y evaluar en NP-250 y en 63.
  2. Entrenar en NP-250 y evaluar en 294 y en 63.
- **Control:** etiqueta al azar y rangos barajados dentro de cada lista.
- **Criterio:** en las dos direcciones, ΔMRR > 0 con IC que excluya 0 frente a la base sin STRAT + H-3b. En NP-250, cero primeros puestos perdidos. Si mueve el líder, primeros netos ≥ 0 en cada panel.
- **Si pasa:** congelar los coeficientes entrenados en 294 + NP-250 y añadirlos como celda final del notebook sin STRAT, en lugar de la celda del prior.

**E-2. No priorizar quitar APRIOR, NPX, UNIQ o VT por separado.**
- S-1 indica que e160 borra su efecto sobre el orden.
- Si el pod se vuelve a encender, basta medir una sola corrida con las cuatro apagadas, en lugar de cuatro.

## Objeción más fuerte

Son 294 consultas de estándares externos, con un panel que domina. El reordenador aprende contrastes entre etapas que pueden depender del instrumento. Myco negativo es la señal de alerta. Si NP-250 no confirma E-1, la línea estructural se cierra con el resultado útil de las secciones 1 y 2: la cadena ya ordena casi tan bien como cualquier recombinación de sus propias etapas, y el techo está en la cobertura (222/294), no en el orden.
