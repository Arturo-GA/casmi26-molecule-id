# Ronda 43 — Aviso operativo: hay que **seleccionar** los dos finales a mano

Fecha: 2026-12-12 (hora de Perú). Corto y operativo.

## El riesgo

**[sin verificar hoy]** Por lo que sé del funcionamiento de Kaggle, si un equipo **no selecciona**
sus envíos finales antes del cierre, la plataforma elige automáticamente **los de mejor puntaje
público**.

Si eso es así aquí, el valor por defecto es **exactamente el peor emparejamiento posible** según
nuestras propias mediciones:

- Nuestros mejores públicos son dos envíos de **0,532** del mismo linaje, que **comparten la
  cabeza** (confirmado por el hilo de experimentos: iter17 solo reordena los puestos 2-25 con
  `KEEP1`).
- Dos finales que comparten la cabeza valen **+0,0024** de ganancia, frente a **+0,0158** de dos que
  disienten en cabeza (rondas 37 y 40).

O sea: **no tocar nada equivale a renunciar a casi todo el valor del segundo final.** No es un error
que se vea en el leaderboard público; se ve el lunes, cuando ya no hay nada que hacer.

## Qué hay que hacer

1. **Verificar** en la página de envíos de la competencia si los dos finales están marcados a mano o
   si están por defecto. Es una mirada, no un cálculo. **No lo puedo comprobar yo**: la página
   necesita sesión iniciada y el navegador está retirado de este flujo.
2. **Seleccionarlos explícitamente**, con el criterio de las rondas 37, 40, 41 y 42: A = el mejor
   actual saneado; B = el que más cabezas mueva entre los que estén a una o dos milésimas.
3. Hacerlo **antes del domingo**, no en la última hora del lunes. Si el cierre es a las 18:59 de
   Perú del lunes 14, el margen para un fallo de plataforma es cero.

## Por qué esta ronda existe

Es la clase de detalle que no aparece en ningún informe técnico y que decide medallas. El resto de
la investigación de hoy vale +0,002 aquí y +0,016 allá; **esto puede valer el 0,0158 entero por no
hacer clic**.

## Lo que esto NO dice

- **No he verificado la regla de Kaggle.** Lo intenté: la documentación oficial
  (`kaggle.com/docs/competitions`) devuelve solo metadatos a la lectura web, y la búsqueda no dio la
  página. Lo doy como **recuerdo de cómo funciona la plataforma, no como dato comprobado hoy**, y por
  eso el primer paso de arriba es verificarlo.
- Aunque la regla fuese otra, seleccionar a mano **no tiene ningún coste**, así que la acción
  recomendada no depende de la verificación.
- No se tocó ningún archivo del repositorio ni ninguna submission.
