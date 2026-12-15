# CASMI 2026, ronda 15: por dónde entran candidatas nuevas a la lista (12-dic-2026, ~04:30 UTC)

La ronda 14 cerró con que reordenar dentro del bloque VT tiene un techo de pocas milésimas. Esta ronda va al techo alto: qué determina que una candidata **entre** a la lista.

**Fuente:** mediciones que la sesión anterior ya dejó en el repositorio y que nadie volvió a mirar. Son de la rama `exp/sesion-8-dic`, en `research_wide/COBERTURA_0531.md`, `rypar/vt_merge_results.json` y `ciead/vt_merge_results.json`, con sus SHA-256. Son anteriores a e160.

## 1. Dato: las dos mitades del problema no son la misma

**Rypar, 43 consultas, 21 fallos finales:**
- 4 fallos tienen la conectividad **dentro** del pool y de la ventana de PubChem congelado, con errores de masa de menos de 0,04 ppm. No es un problema de cobertura, es que el canal los excluye.
- 17 fallos no están en PubChem actual, ni en COCONUT de diciembre, ni en las ventanas de ISDB e ICEBERG. Los 17 vienen de *Paulownia tomentosa*.
- **El VT bruto ya produjo la conectividad correcta de 3 de esos 17**: mimulona F, tomentona B y paulodiplacona A. La inserción, que mete solo un bloque de los 8 primeros candidatos nuevos, deja fuera a dos de las tres, que estaban en las posiciones 10 y 16 de las opciones nuevas.

**CIeaD, 200 estándares, 39 fallos finales:**
- **33 de los 39 están en la unión de los catálogos.** El VT bruto no recupera ninguno.

**Inferencia:** son dos cuellos de botella distintos y en paneles distintos. En CIeaD el problema es casi todo de orden y de puertas, no de generación. En Rypar el problema es de cobertura real, y ahí el VT sí fabrica la respuesta pero el corte de 8 la tira.

## 2. Dato: el bloque VT solo ayuda donde hay derivados de clase 3, y cuesta donde no los hay

Las cuatro variantes de inserción, medidas sobre las mismas listas reconstruidas:

| Variante | Rypar, ΔMRR | rescates / pérdidas | CIeaD, ΔMRR | rescates / pérdidas |
|---|---:|---|---:|---|
| nativa, bloque de 8 por score | **−0,0298** | 2 / 1 | **−0,0373** | 0 / 1 |
| sin relleno | −0,0083 | 1 / 0 | −0,0096 | 0 / 0 |
| sin relleno, líder protegido | +0,0033 | 1 / 0 | −0,0063 | 0 / 0 |
| bloque a la cola, líder protegido | **+0,0034** | 2 / 1 | −0,0063 | 0 / 0 |

**Inferencia, y es la conclusión de la ronda:**
- La inserción nativa cuesta entre 0,030 y 0,037 de MRR en los dos paneles. Lo que paga ese costo son los **2 rescates de Rypar**, que son precisamente derivados de clase 3 de *Paulownia*.
- En CIeaD, donde 193 de 200 verdades están en los catálogos, el bloque rescata **cero** y solo desordena. En Rypar rescata dos.
- Esto explica de forma coherente lo que pasó en el público: quitar el VT costó unas 0,05, así que el test oculto sí tiene derivados de clase 3, y el bloque los está pescando. Y explica por qué mis paneles me engañaron en la ronda 8: miden el costo del bloque sin medir su beneficio, porque casi no tienen clase 3.
- **La lectura operativa:** la mejora no es "más puestos para todos", que es lo que se está probando ahora. Es **meter el bloque solo cuando la consulta parece no tener respuesta en el catálogo**, y mandarlo a la cola cuando sí la tiene. En CIeaD eso ahorra 0,037 sin perder nada, y en Rypar conserva los dos rescates.

**Advertencia honesta:** estas cifras son anteriores a e160, que repara parte del desorden que el VT provoca, así que el costo real del bloque en la base completa es menor que 0,037. Lo que no cambia es el signo: cero rescates en el panel sin clase 3 y dos en el panel con clase 3.

## 3. Dato: las reservas de cola ya se probaron y son nulas

Reservar el puesto 25 para la primera identidad del canal PubChem o de Engine 2 que esté en prefusión y en el overflow pero ausente del ranking final:
- CIeaD: 80 listas cambiadas, +0,00040, dos respuestas en el puesto 25, sin pérdidas.
- Rypar: ΔMRR 0. Myco: ΔMRR 0.

**Inferencia:** el canal de reserva por acuerdo de motores está agotado. No vale gastar más tiempo ahí.

## 4. Cota de lo que queda

- Los dos rescates de VT que el corte de 8 descarta en Rypar valen 2/43 ≈ **0,047** si entran al puesto 1, o 0,0019 si entran al 25.
- Los 4 fallos de Rypar que están en el pool valen hasta 4/43 ≈ 0,093 en el puesto 1.
- Como Rypar son 43 consultas de un solo origen botánico, no se puede extrapolar la proporción al test. Lo que sí se puede leer es la dirección.

## Propuesta medible

**R-1, inserción condicional del bloque VT.** Es la Q-4 de la ronda 12, ahora con evidencia de por qué debería funcionar.

- **Regla:** si la consulta tiene coincidencia de biblioteca o el líder del catálogo tiene evidencia fuerte, el bloque VT va **a la cola** con el líder protegido. Si no la tiene, el bloque entra como ahora, y con el corte subido de 8 a 16 para recuperar las posiciones 10 y 16.
- **Medición:** panel enmascarado para la mitad de clase 3, y CIeaD o las 294 para comprobar que la mitad de clase 2 no se degrada. Hay que informar las dos mitades por separado, porque el promedio de las dos esconde el efecto.
- **Criterio de éxito:** ΔMRR ≥ 0 en el panel de clase 2 y ΔMRR > 0 con IC95 que no cruce 0 en el enmascarado.
- **Costo:** bajo. Las listas y el código de replay ya están en `research_wide/vt_overlay_replay.py`.

**Lo que NO recomiendo:** subir el peso del VT o sus puestos de forma incondicional, que es la variante en vuelo. Con estos números, en consultas que ya tienen la respuesta en el catálogo eso resta, y esas son la mayoría.
