# ¿Varía el puntaje público entre corridas del mismo pipeline?

Medido el 2026-12-13 con `exp102/rerun_var.py` → `exp102/rerun_var.log`, sobre los **50 envíos** del
ledger (`nocturno/envios_kaggle.txt`, reconstruido desde la API), 47 de ellos con puntaje.

La pregunta importa porque, si una misma configuración puntúa distinto en dos corridas, ninguna
diferencia de 0,003 (A contra B) significa nada, y las guardas de tiempo del pipeline serían
sospechosas de recortar etapas en silencio.

## (1) Reenvíos idénticos con dos puntajes: **ninguno**

No hay en el ledger ningún par de envíos con la misma descripción y distinto puntaje. **El ledger no
prueba variabilidad entre corridas.** Tampoco la descarta: solo dice que no hay evidencia de ella.

Aviso de método, porque mi primera versión de esta comprobación se equivocó: encontró **14 parejas**,
y las 14 eran envíos **con la descripción vacía** comparados entre sí, porque `'' == ''` es cierto.
Los seis sin descripción son `59283869`, `59022950`, `58314109`, `58171962`, `58148254`, `58148248`.
Es la cuarta vez hoy que un detector mío encuentra cero y reporta algo; ahora la exclusión es
explícita y el script imprime a quién excluye.

## (2) Parejas casi idénticas con públicos separados por ≥ 0,02: **ninguna**

Con similitud de descripción ≥ 0,55 (Jaccard sobre palabras) y salto ≥ 0,02, no pasa ninguna pareja.
Las variantes que se diferencian en una capa pequeña puntúan todas dentro de ~0,01 unas de otras.

## (3) Lo que sí dice el ledger, leyendo las referencias que los envíos se hacen entre sí

**Evidencia a favor del determinismo.** `58860995` declara en su propia descripción que su celda GEN
v1 es «identical to 58833337». Los dos puntúan **0,509**, el mismo valor. Es el par más limpio que
hay, y sale igual.

**El único caso que parece una corrida degradada.** `58960402`, descrito como «REPRO probe on our
stack FIX3», puntúa **0,491** contra el **0,509** de la base `58860995` que cita: **−0,018**. Sus tres
hermanas del mismo lote —`58960421` KEEP1F, `58962045` GEN08, `58963446` NOGEN— puntúan **0,509,
0,509 y 0,509**, o sea exactamente la base. Que tres de cuatro reproduzcan el valor exacto y la
cuarta pierda 0,018 **es más compatible con que la sonda REPRO cambiara algo que con ruido de
plataforma**, pero no lo puedo decidir desde el ledger: habría que leer su notebook.

**Un reenvío declarado por error de sistema, sin pareja útil.** `59557213` dice «Exp19 retry 1. Same
verified v2 as 59556794 after Kaggle system error» y puntúa 0,522; **`59556794` no aparece en el
ledger**, porque el error de Kaggle impidió que llegara a puntuar. No hay par que comparar.

**Las tres variantes de VT sobre A** (`59724575` 0,531, `59721959` 0,530, `59724571` 0,529, todas
citando a `59637501` 0,532) caen en una banda de 0,003 por debajo de A. Consistente con lo medido en
`vt_capa.md`: tocar VT en esa dirección no mejora, y el efecto es pequeño, no catastrófico. El
catastrófico fue **deshacer la fusión** (`59704742`, 0,483).

## Conclusión

**No hay evidencia de que el mismo pipeline puntúe distinto en dos corridas**, y hay un par
(0,509/0,509) que apunta a lo contrario. Así que las diferencias pequeñas del público —el 0,003 entre
A y B— **no se pueden achacar a variabilidad de corrida**; son diferencias reales pero dentro del
ruido de muestreo de unas 130 moléculas públicas, que es otra cosa.

Lo que esto **no** cierra: la posibilidad de que una corrida concreta recorte etapas por guarda de
tiempo. Para eso hay que leer los logs de etapa, no el ledger. Ver `inputs_finales.md`, donde los
inputs montados sí resultaron idénticos en A, B, 59704742 y C, y donde queda pendiente el recuento de
filas por etapa de C, que corrió en **P100** mientras los otros tres corrieron en **T4**.
