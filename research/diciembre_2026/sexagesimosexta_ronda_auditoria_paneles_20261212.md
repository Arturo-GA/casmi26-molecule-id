# Ronda 66 — auditoría: qué decisiones vigentes se apoyan en paneles contaminados

Fecha: 2026-12-12. Autor: hilo "Averiguar cómo es el test oculto".
Fuentes leídas: rama `origin/exp/sesion-8-dic`, carpeta `investigacion/` (`segundo_final.md`,
`b_fusion_k.md`, `extlib_tau.md`, `z1_rypar.md`, `ice_ceguera.md`, `iceberg_procedencia.md`,
`swap_rank2.md`, `relleno_ventana_corta.md`), más `docs/TRASPASO_20261111.md` y el commit
`3672517` de `origin/main`.

Estado de los paneles: **np250 tiene 248 de 250 verdades en el train** (mide memoria), el panel de
ésteres de líquenes tiene sus **313 en train**, y quedan **limpios** Rypar (43) y el de 200, que
suman con p294 + p63 las **357 limpias**.

## La tabla

| Decisión vigente | Panel en que se basa | ¿Re-medir en las 357 limpias? |
|---|---|---|
| **A (59637501) como final principal** | **solo el tablero público** (0,532 frente a 0,529). Ningún panel la respalda: en las 357 limpias B gana +0,0155 y en las 248 memorizadas también, +0,0077 | **No se puede**: el tablero es el único instrumento con traslado, y su sd es 0,0231. Es una decisión de criterio, no de medida |
| **B = sin STRAT como segunda final** | **357 limpias** (+0,01555, IC95 [+0,00881, +0,02267]) **y** 248 memorizadas (+0,00773, IC95 [+0,00101, +0,01579]) | **No. Ya está en limpio**, y en los dos regímenes |
| **Overlay ExtLib y su umbral TAU** | **np250 y nada más.** `extlib_tau.md`: de las 357 limpias, **0 verdades** son alcanzables en la biblioteca externa; en np250 lo son **216 de 250 (86,4 %)** | **No es re-medible: es inmedible en limpio.** Candidato número uno a apagar en B (ver abajo) |
| **Bloque VT (apagado salvo puerta)** | tablero público + reconstrucciones de la etapa VT con deltas −0,0056 / −0,0199 / −0,0273. El propio informe advierte que el MRR absoluto es previo a FRNet y a la cola | **Sí, conviene confirmar** sobre qué subconjunto se calcularon esos deltas. Si fue sobre las 607, np250 pesa el 41 % |
| **Guardas del intercambio neuronal de rango 1: `_LIB_GUARD = 0,825`, `_W_SPEC_FC = 0,35`** | **No documentado en el repo.** Vienen del linaje público con "nuestras guardas" | **Sí, y es la más importante**: la fusión bloquea el puesto 1 (`FUSE_KEEP1`), así que **estas dos constantes son las que deciden la cabeza**, y la cabeza es donde está todo el valor |
| **`FUSE_KEEP1` / `force_lock_r1` (cabeza bloqueada, fusión solo en 2-25)** | ajena: viene marcada "True-Benchmark Verified" en el módulo público | No. Es estructura heredada, no una decisión nuestra |
| **Cobertura de aductos de ICEBERG/GLACIER: `COV = ('[M+H]+','[M+Na]+')`** | **limpio y medido**: 49 de 607 listas ciegas; en las 357 limpias el grupo ciego (n = 15) saca MRR 0,296 y 3/15 de top-1. Los pesos 2.1 sí tienen índice para `[M-H]-`, `[M+Cl]-`, `[M+CHO2]-` y `[M+NH4]+`, y el presupuesto de tiempo no lo justifica (2.820 s de un tope de 8,65 h) | **No hace falta re-medir: ya está en limpio.** Es la única mejora de esta auditoría con evidencia limpia a favor |
| **Z-1, castigo por intensidad no explicada (descartado)** | **Rypar, limpio** (43 consultas, 33 usables): gana 1 de 10 y rompería 6 de 7 | No. Descarte sobre panel limpio |
| **Regla de intercambio puesto 1 ↔ 2 (descartada)** | **607 completas** (529 con pares), que incluyen np250 | **Sí, con matiz**: np250 infla la corrección del puesto 1 (MRR 0,938), así que el descarte pudo salir *más* negativo de lo que sería en limpio. El descarte es conservador, pero el número no es el limpio |
| **Procedencia de ICEBERG/GLACIER (pesos MassSpecGym, MIT)** | verificación documental, sin panel | No |
| **Ventana de masa 10 ppm y relleno de listas** | conteos estructurales sobre las 607 listas (0 de 15.175 fuera de ventana; 4 listas cortas) | No. No dependen del panel |

## El hallazgo: el overlay ExtLib es un componente sostenido por memoria

Es exactamente el caso que la auditoría buscaba. El overlay solo puede acertar donde la verdad
está en la biblioteca externa, y eso ocurre en **86,4 % de np250** y en **0 % de las 357 limpias**.
Cualquier ganancia que se le haya medido sobre el panel completo viene, por construcción, del
subconjunto memorizado.

**Pero no recomiendo apagarlo a ciegas, y esta es la parte que hay que leer dos veces.** El test
real **sí tiene un régimen memorizado**: la clase 1 se define por tener espectros públicos. np250
no es "falso", es **el mismo régimen que la clase 1 del test, sobrerrepresentado**. Y la
distribución entre clases del test **permanece oculta** por decisión del anfitrión. Así que:

- Si la clase 1 es una fracción apreciable de las ~400 moléculas, el overlay ayuda de verdad y
  apagarlo pierde puntos.
- Si es marginal, el overlay solo añade ruido en el resto.

Lo que sí se puede decidir con lo que hay: **el overlay es el candidato natural para diferenciar la
final B**, porque es el único componente grande cuyo efecto es ortogonal entre regímenes. Apagarlo
en B y dejarlo en A cubre las dos hipótesis a la vez, que es justo para lo que sirven dos finales
(rondas 54 y 60). No hay que elegir: hay que repartir.

## Las dos acciones que saca esta auditoría

1. **Ampliar `COV` de ICEBERG/GLACIER a los aductos que los pesos ya indexan.** Evidencia limpia,
   49 listas afectadas, 15 de ellas en las 357 limpias con MRR 0,296, y cero coste de GPU.
   Aplicable a los dos finales.
2. **Dejar el overlay ExtLib encendido en A y apagado en B** (o al revés), en vez de discutir si
   "sirve". Convierte una incertidumbre no medible en cobertura de las dos ramas.

Y una pregunta que hay que contestar antes del lunes: **de dónde salen `_LIB_GUARD = 0,825` y
`_W_SPEC_FC = 0,35`.** Deciden la cabeza y no hay en el repo rastro de con qué panel se fijaron.
Si se fijaron sobre las 607, están ajustadas con un 41 % de memoria.

## Lo que no afirmo

No he ejecutado nada: esto es lectura de los informes de la rama `exp/sesion-8-dic` y del commit
`3672517`. No he visto el código del kernel final, así que no sé con certeza qué componentes están
activos en el archivo enviado; la tabla recoge lo que esos informes declaran vigente.
