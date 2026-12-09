# Paso 3: guarda de cabeza ("agregar antes de rankear")

## Qué hay para validarla

Cambios del primer puesto en los 294 replays de 0,531. Fuente: `exp19/tail_only/head_events.py` y `head_events.json`.

| Brazo | Primeros ganados | Primeros perdidos | Rescates top 25 |
|---|---:|---:|---:|
| Exp19 (cabeza + cola) | 9 | 3 | 4 |
| FRNet protegido solo | 11 | 3 | 0 |
| Exp64 (FRNet + respaldo Exp19 + cola) | 19 | 6 | 4 |
| Exp64 con espectro donante | 15 | 6 | 4 |

- Los cabezales de respaldo de Exp19 que Exp64 añade sobre FRNet son **8 ganados y 3 perdidos**, repartidos en los tres paneles. Ejemplos: angustone B, Sesamol y Tectol ganados; diplacol, 2-isobutyl-3-methoxypyrazine y Rubiginosin A perdidos.
- En total hay unos 25 eventos de cabeza. Un rasgo de consenso por molécula (suma de log-puntajes por energía o espectro consenso) usado como freno tendría que aprender cuándo NO cambiar la cabeza **a partir de unos 9 eventos negativos**. Con validación agrupada por familia, ningún intervalo puede excluir cero con ese tamaño.
- No se entrenó nada: sería sobreajuste disfrazado.

## La evidencia que sí pesa: el tablero

- Exp19 con cabeza (envío 59557213) dio **0,522 público frente a 0,531**. En los paneles el mismo cambio había sido +0,014, con 9 ganados y 3 perdidos.
- Los paneles (estándares de Rypar, CIeaD y Myco) **no predicen bien** el efecto de los cambios de cabeza en el test.
- La guarda más simple y robusta: **no usar cabezales de ICEBERG + ISDB en la elección final** salvo que el tablero lo confirme.

Decisión operativa: leer Exp64 frente a FRNet solo.

- Si Exp64 queda por debajo de FRNet solo, se descartan los cabezales de Exp19. Para las elecciones finales quedan FRNet solo (si está en 0,531 o más) y Exp19 solo cola (desempate).
- Si FRNet solo también baja de 0,531, se descarta todo cambio de cabeza y se elige 0,531 + cola.
- El público tiene unas 125 moléculas. Una diferencia de 0,005 son 1 o 2 primeros puestos, así que se lee como señal débil y no como veredicto.
