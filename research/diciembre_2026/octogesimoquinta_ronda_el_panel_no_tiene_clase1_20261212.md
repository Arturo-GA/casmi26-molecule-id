# Ronda 85 — El panel limpio no tiene ni una consulta de clase 1

Fecha: 12-dic-2026. Encontré esto leyendo `experiments/sesion_20261208/20261209/exp93/`, que es la
comparación de los cuatro finales sobre las 357, reponderada al perfil del test privado.

## Dato

`finales_escenario.json`, campo `composition.clase`: **`clase2: 299, clase3: 58`**. No existe la
clave `clase1`: **cero de 357**. La definición de `finales_escenario.py` es la correcta:
clase 1 = la verdad tiene espectros de referencia en `train.parquet`.

Coherente con eso, en todos los escenarios `c1_first_gain` y `c1_first_loss` valen 0: no hay
consultas de clase 1 que ganar ni perder.

El perfil privado que usa ese mismo análisis pide, en cambio, clase 1 = **0,28** en el escenario
base, 0,16 en el alternativo y 0,15 en el de estrés.

## Inferencia 1 — el reponderado no puede representar lo que pide

`rake()` solo ajusta un nivel «si hay filas» de ese nivel. Sin filas de clase 1, el objetivo de
clase 1 se cae y el resto se renormaliza: en el escenario base, clase 2 y clase 3 se reparten el
0,72 restante y terminan en 0,278 y 0,722 en vez de 0,20 y 0,52. O sea que el escenario «base»
entrega una mezcla distinta de la que declara, y entre el 15 % y el 28 % del test previsto no está
representado por ninguna consulta.

## Inferencia 2 — un mecanismo cuantitativamente viable para la inversión de VT

El panel mide 0 % de clase 1 y el leaderboard público tiene ~16 % (≈ 21 de 130 moléculas). Si
quitar VT ayuda en clases 2-3 y perjudica en clase 1, el panel ve +0,025 y el público ve −0,049.
Las cuentas cierran sin pedir efectos raros: −0,049 × 130 = 6,37 de suma de recíprocos, repartido
entre ~21 moléculas da |d| medio **0,30**, que es un movimiento normal, no extremo. Es el primer
mecanismo que he visto que cuadra en magnitud.

**Evidencia en contra, y hay que decirla.** El panel np250 está contaminado (248 de 250 en train),
o sea que es clase 1 casi puro, y ahí quitar VT dio **+0,0056**, no negativo. Si el daño fuera de
clase 1, np250 debería haberlo mostrado. La salida sería que la clase 1 de np250 está saturada
(la búsqueda en biblioteca gana sola, con VT o sin VT) mientras que la clase 1 del test no lo
está, pero eso es una conjetura, no un dato.

## Qué hacer con esto

1. No tocar la decisión del par A+B por esto: no hay tiempo de medir clase 1.
2. Sí dejarlo escrito en el traspaso: **ninguna de las 357 consultas limpias mide clase 1**, así
   que ningún resultado del panel dice nada sobre el 15-28 % del test que el propio perfil asigna
   a esa clase. Eso incluye todo lo que toca la búsqueda en biblioteca y APEX_EXTLIB.
3. Para después del cierre, si se quiere un panel honesto, hay que construir consultas de clase 1
   con la máscara que el propio archivo define: quitar solo los espectros de la verdad de su
   biblioteca de origen.

## Fuentes

- `experiments/sesion_20261208/20261209/exp93/finales_escenario.json` y `finales_escenario.py`
- `experiments/sesion_20261208/20261209/exp93/perfil_test_privado_pesos.json`

## Addenda (23:52 UTC) — retiro el mecanismo

El hilo del test oculto lo refuta con una cuenta que no admite discusión: si quitar VT costara
|d| ≈ 0,306 por molécula de clase 1, en np250, que son 250 moléculas de clase 1 casi puras, se
esperaría −0,306, y lo observado fue **+0,0056**. Factor 55. No es tensión, es refutación.

Y mi salida por saturación tampoco sirve: np250 tiene MRR ≈ 0,94, y **la saturación limita lo que
se puede ganar, no lo que se puede perder**; desde 0,94 hay sitio de sobra para caer a 0,63. Queda
solo la variante de la redundancia (en np250 el acierto aparece igual por otros canales y en el
test no), que es coherente pero no falsable con lo que tenemos, así que no la cuento como
respaldo.

**Lo que sobrevive, y es más grande de lo que yo mismo escribí:** el censo no afecta solo a VT.
*Todos* los deltas con los que hemos trabajado se midieron sobre una población con cero clase 1
(B−A +0,01881, C−B +0,01964, C−A +0,03850), mientras el test tiene entre el 16 % y el 28 %. np250
es la única evidencia de clase 1 del proyecto. Es un punto ciego estructural, no un detalle.

**Y sobrevive la consecuencia 1,** que es un defecto comprobable del código y no una conjetura:
`rake()` solo ajusta niveles que tienen filas, así que `finales_escenario` declara una mezcla y
entrega otra (0,278 y 0,722 en vez de 0,20 y 0,52). Sus salidas no significan lo que dicen.
