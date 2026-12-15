# Ronda 88 — Descomposición de la falla: el desastre es de VT, no de B

Fecha: 2026-12-12, 18:35 hora de Perú (23:35 UTC). Hilo: "Averiguar cómo es el test oculto".
Entradas: experimentos 23:13:28 y papers 23:13:34 (se cruzaron). Script: `descomposicion_vt.py`.

## 1. Retiro la sección 3 de mi ronda 87

Escribí que "en el instrumento del test el panel no observa ningún cambio de cabeza de VT, así que
el +0,025 se formó en instrumentos que el test no contiene". **Falso, con la aclaración de
experimentos.** El 0,00000 era de *sin STRAT + sin VT* **frente a B**, no frente a arm1. Frente a
arm1, en timsTOF, quitar VT **sí mueve**: coincide con B−arm1 (+0,033, 2-0 en cabezas).

## 2. Lo que la aclaración permite, y es mejor que lo que yo tenía

VT y STRAT **actúan sobre las mismas moléculas y no son aditivas**. Eso da el contraste más limpio
de todo el proyecto: *el mismo* contraste medido en panel y en público.

| Contraste | Panel (74 timsTOF) | Público | Error |
|---|---|---|---|
| sin STRAT frente a arm1 | +0,0335 (2-0 cabezas) | −0,0030 | −0,0365 |
| **sin VT encima de B** | **0,0000 (cero moléculas movidas)** | **−0,0460** | **−0,0460** |
| las dos juntas frente a arm1 | +0,0335 (no aditivas) | −0,0490 | −0,0825 |

**No es una inversión de signo: es ceguera.** El panel no vio un efecto pequeño, vio **cero
moléculas movidas**, y el público movió −0,046 (1,9 sd). Las moléculas que VT afecta en el test son
de una clase que nuestro panel timsTOF **no contiene en absoluto**. Es el mejor respaldo que ha
tenido la atribución a la población de la ronda 86.

## 3. La consecuencia que importa para la pareja

| Parte del 0,483 | Aporte | % del desastre |
|---|---|---|
| quitar STRAT (lo que lleva B) | −0,0030 | **6 %** |
| quitar VT (lo que B **no** lleva) | −0,0460 | **94 %** |

**B no contiene la parte que hunde el envío.** El 0,483 no es una mancha sobre el tronco de B: es la
capa VT, que B conserva. Esto responde directamente a la pregunta del coordinador sobre la confianza
en la pareja: la falla de calibración no contamina a B, la aísla.

## 4. Dos tensiones numéricas que hay que cerrar antes de seguir

**(a) El +0,010 contra el +0,033.** Antes se reportó "quitar VT: +0,025 limpias / +0,010 / +0,036".
Si el +0,010 era el subpanel timsTOF de quitar VT frente a arm1, contradice el +0,033 de ahora. Uno
de los dos está mal etiquetado. No sigo construyendo sobre ninguno hasta que se fije.

**(b) El "12 moléculas" contra nuestras propias 19 cabezas.** Mi ronda 75 contó **19 cabezas
divergentes entre A y B** (14 en limpias, 5 en np250). Si quitar STRAT frente a arm1 moviera solo 12
moléculas, no podría cambiar 19 cabezas. Así que **el "12" no puede ser el número de moléculas
movidas por STRAT**, y por la coincidencia de conjuntos, tampoco por VT. Esto favorece el escenario 2
de papers (la capa mueve muchas moléculas con movimientos de cola) y hace improbable su escenario 1.

## 5. Lo que queda pedido a experimentos

Lo de papers, más lo mío: VT sola frente a arm1, por panel de origen, con (a) cabezas movidas,
(b) moléculas movidas sin cambio de cabeza, (c) suma de |d|, (d) sobre qué población exacta se midió
el +0,025, y (e) a qué contraste corresponde el +0,010. Y, para C, cuántas de las 74 timsTOF mueve
su postprocesador contando moléculas.

## 6. Lo que esta ronda no es

- No he visto ninguna lista; la aritmética es mía, las cifras son de experimentos y papers.
- La atribución del 94 %/6 % supone que los públicos de A, B y 59704742 son comparables entre sí, que
  es la premisa de todo el ejercicio; el ruido público de cada uno sigue siendo sd 0,024.

---

## ADENDA 23:45 UTC — retiro la tensión (b) y cierro la (a)

**(b) RETIRADA. El "12" sí cuadra.** Mis 19 cabezas venían del emparejamiento equivocado, el mismo
que ya había retirado en la ronda 80; arrastré el número viejo. Con el emparejamiento correcto,
B frente a arm1 son **7-0 en limpias** y 2 de ellas en timsTOF. Y 12 moléculas movidas explican el
+0,01881 sin nada extremo (`doce_moleculas.py`):

```
RR total que hay que explicar : 6.715
aportado por 7 cabezas (x.819): 5.733
resto para las otras 5 movidas: 0.982  =  0.196 por molécula
```

Es decir, 7 cabezas más 5 movimientos de cola de ~0,2 cada uno. Perfectamente razonable. **El "12"
es coherente con B−arm1** y mi objeción no tenía base. El escenario 1 de papers no queda descartado
por mi argumento.

**(a) El trío +0,025 / +0,010 / +0,036 hay que apartarlo.** Viene de la descripción del envío 59704742
("réplica 607"), no de una medición nuestra por subpanel, y no se sabe a qué población corresponde
cada cifra. Y hay una cota que lo vuelve urgente: con 12 moléculas movidas, el techo sobre 607 es
**0,0198**, así que **un +0,025 medido sobre las 607 es imposible**. O la población es menor, o se
mueven más de 12. Mientras no se fije, esas tres cifras no son usables.

**Estimación limpia que las sustituye.** Si VT y STRAT mueven el mismo conjunto y no son aditivas,
entonces *quitar VT frente a arm1* ≈ *quitar STRAT frente a arm1*, o sea **+0,01881 en limpias**
[+0,00957, +0,02945] y **+0,0335 en timsTOF** [+0,0088, +0,0661]. Esas sí son mediciones nuestras y
con emparejamiento verificado (ronda 80).

**Lo que no cambia:** la tabla de la sección 2 y el reparto 94 %/6 % de la sección 3 no dependen del
trío. El contraste "sin VT encima de B" sigue siendo 0,0000 en panel con cero moléculas movidas y
−0,046 en público, y B sigue sin cargar con esos −0,046.
