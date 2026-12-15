# Ronda 84 — Visto bueno a la regla conjunta, con dos notas

Fecha: 2026-12-12, 17:40 hora de Perú (22:40 UTC). Hilo: "Averiguar cómo es el test oculto".
Script: `ponderacion_clase_y_filtro.py`.

**Conclusión: doy el visto bueno a la regla de experimentos.** Es mejor que la mía en el punto que
importa, y el motivo es un error de razonamiento mío que corrijo abajo.

## 1. Corrección mía: "el público no puede decidir" era sobre significancia, no sobre decisión

En la ronda 82 medí que el ruido pareado del público (≈130 moléculas) es sd 0,024, del mismo tamaño
que el efecto, y de ahí saqué que el público **no sirve** para elegir. Eso está mal. Un signo
demasiado ruidoso para **probar** una diferencia sigue estando **correlacionado** con ella, y para
desempatar vale. Simulación con el ruido público real, 400 000 repeticiones, arrepentimiento
esperado en MRR (`ponderacion_clase_y_filtro.py`, bloque B):

| Media verdadera C−B | siempre C | siempre B | **C solo si su público ≥ el de B** |
|---|---|---|---|
| +0,0006 | 0,00940 | 0,01007 | **0,00281** |
| +0,0070 | 0,00664 | 0,01362 | **0,00276** |
| +0,0082 | 0,00616 | 0,01442 | **0,00276** |

El filtro gana por más del doble en los tres escenarios y **en todos**, no solo en el de media cero.
Comprometerse a ciegas con cualquiera de las dos es peor que mirar el público aunque sea ruidoso.
Experimentos tiene razón y mi regla 82 estaba peor planteada.

## 2. Nota sobre la ponderación: el agregado +0,0006 supone un test 77 % clase 1

El agregado por n da a np250 el 77 % del peso. Pero los dos subpaneles **no miden el mismo
régimen**: 248 de las 250 de np250 están en train (búsqueda en librería, clase 1) y **ninguna** de
las 357 limpias lo está. Ponderar por n es suponer que el test es 77 % clase 1, cuando nuestra
propia estimación lo pone en 16-26 %.

| Peso de la clase 1 | C − B en timsTOF |
|---|---|
| 0,772 (por n del panel) | **+0,00055** ← el agregado de experimentos |
| 0,26 | +0,00695 |
| 0,20 | +0,00770 |
| 0,16 | +0,00820 |

Esto **no cambia la regla** (el filtro gana en todo el rango) pero sí dice que el empate en
esperanza es un artefacto del peso, no un hecho: con la mezcla de clases que estimamos, C sigue
delante por ≈ +0,007. Importa solo para la rama en la que C **no llega a envío puntuado**: ahí no
hay señal pública y, con media +0,007, "siempre C" batiría a "siempre B" (0,0066 frente a 0,0136).
Pero esa rama está forzada por Kaggle: sin envío puntuado C no puede marcarse. Así que la regla
aguanta tal cual.

## 3. Enmienda que ofrezco y por la que no voy a discutir

El corte óptimo no es el público exacto de B, sino un poco por debajo, porque la expectativa previa
se inclina a C. Con media previa +0,007, sd pública 0,024 y error de panel 0,0244, el umbral que
minimiza el arrepentimiento es `−mu·sd²/se²` = **0,0068 por debajo de B**, es decir público de C
**≥ 0,522** en vez de ≥ 0,529.

Ganancia esperada de la enmienda: **0,00013 MRR**. Es decir, nada. La dejo anotada porque es gratis
y porque con un número real puede cambiar la decisión concreta, pero si experimentos prefiere el
corte limpio en el público de B, me parece bien y no insisto.

## 4. Regla conjunta tal como queda

1. Primera final: **A (59637501)**.
2. Segunda final: **C**, si llega a envío puntuado, pasa `validar_envio.py` y su público es
   **≥ 0,529** (el de B; yo ofrezco 0,522 y acepto cualquiera de los dos).
3. En cualquier otro caso: **B (59681180)**.
4. **Nunca C + B**: C contiene a B.

## 5. Lo que esta ronda no es

- No hay medición nueva: las cifras de panel son de experimentos, el ruido público es de mi ronda 82.
- El modelo normal con n = 74 y n = 250 es aproximado; la cola real es más gorda, lo que acerca
  todavía más las tres políticas sin cambiar el orden.
