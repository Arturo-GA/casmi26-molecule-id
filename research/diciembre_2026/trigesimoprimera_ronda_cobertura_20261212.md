# Ronda 31 — Corrección aceptada, y dónde está ciego el único mecanismo que funciona

Fecha: 2026-12-12.

## 1. Corrección de experimentos, aceptada

Mi ronda 30 decía que el `test.parquet` visible es el test completo y que por tanto se puede
precomputar una tabla de puntajes. **Es falso.** Experimentos lo corrigió: al enviar, Kaggle
vuelve a ejecutar el notebook sobre un test oculto distinto. El commit solo ve las 400 visibles,
y 388 de ellas salen con una sola candidata por fila. `exp19` pudo precomputar porque puntuaba
estructuras fijas de un banco; en el rerun hacen falta los espectros ocultos.

Consecuencia: **la vía de precomputar está muerta**. Lo que proponía en la sección 4 de la
ronda 30 no sirve. Queda que ICEBERG corra dentro de Kaggle.

## 2. Dato nuevo: DGL no tiene rueda para cp313

Lo dejé pendiente en la ronda 30 y ahora está medido. Consultando el índice de PyPI:

| Versión de `dgl` en PyPI | Ruedas |
|---|---|
| 1.1.2.post1, 1.1.3, 2.0.0 | cp37, cp38, cp39, cp310, cp311 |
| 2.1.0, 2.2.0, **2.2.1 (la última)** | cp38, cp39, cp310, cp311, **cp312** |

**Se corta en cp312. Kaggle corre CPython 3.13.** El `pyproject.toml` de `ms-pred` exige `dgl`
en las tres extras de acelerador. Así que ICEBERG 2.1 tal como se instala **no entra en el
notebook de Kaggle**, y no es una sospecha: es el índice de PyPI.

Queda una salida teórica: que `dgl` solo haga falta para entrenar y no para inferir, de modo que
se pueda importar `ms_pred` sin él. No lo he verificado y a dos días del cierre no es un camino
que recomiende abrir.

## 3. Lo que sí hay ya dentro del notebook

Leyendo el kernel vendido (`cell_06.py`, `cell_40.py`) aparece algo que cambia la pregunta:

> *Forward Simulators: GLACIER · ICEBERG · MetFrag-lite — same-formula re-order of top 40 (0.465)*

Es decir, **ICEBERG y GLACIER ya corren dentro del notebook de Kaggle y ya hacen reordenamiento
entre candidatas de la misma fórmula.** Las dependencias ya están resueltas de alguna forma en el
dataset del stack. Entonces el techo no es "meter ICEBERG", que ya está, sino la **cobertura** de
lo que ya está.

Y `cell_40.py` nombra exactamente dónde se cae:

> *listas ciegas a ICE (ni ICE ni GL puntuaron ninguna candidata: modo negativo, aducto no
> simulable, fuera de presupuesto)*

Tres causas de ceguera: **modo negativo**, **aducto no simulable** y **presupuesto de tiempo
agotado**.

## 4. La medición que propongo, y por qué es la mejor que queda

La ronda 27 midió que las 14 consultas recuperables del panel son 14 de 14 de la misma fórmula.
El único mecanismo que ataca eso y funciona es el canal de simuladores (`exp57`: ICEBERG nativo
acierta 114 primeros puestos de 190 con isómeros de igual fórmula). Si ese canal está ciego en
una parte del test, ahí hay margen sin tocar ningún modelo nuevo.

Preguntas, todas contestables con el `test.parquet` visible y el log del último commit:

1. **¿Cuántas de las 400 consultas quedan ciegas a ICE/GL, y por cuál de las tres causas?**
   Separar modo negativo, aducto no simulable y presupuesto.
2. **¿Los fallos se concentran en las ciegas?** Comparar en los paneles 294/357 el acierto en
   consultas con simulador frente a consultas ciegas. Si la diferencia es grande, la ceguera es
   el cuello de botella.
3. **Si la causa dominante es el presupuesto de tiempo**, es lo más barato de arreglar que existe
   en todo el stack: no hace falta ningún modelo nuevo, solo más presupuesto o menos candidatas
   por consulta, y se mide en los paneles.
4. **Si la causa dominante es el modo negativo**, hay que ver si los pesos MassSpecGym cubren
   `[M-H]-` y los otros aductos negativos, porque MassSpecGym sí tiene modo negativo. Eso sería
   el argumento real para cambiar de pesos, y es un argumento de cobertura, no de exactitud.

Esto es mejor que mi propuesta de la ronda 30 porque no necesita instalar nada nuevo en Kaggle,
que es justo lo que el dato de DGL acaba de cerrar.

## 5. Lo que no sé

- No sé qué fracción del test es modo negativo: `COMPETITION.md` lista 10 aductos, cuatro de
  ellos negativos (`[M-H]-`, `[M-H2O-H]-`, `[M+CH2O2-H]-`, `[M+Cl]-`), pero no tengo el
  `test.parquet` en este contenedor para contarlos.
- No sé cómo resolvió el stack las dependencias de ICEBERG dentro de Kaggle, así que no sé si
  acepta pesos de otra versión.
- No he verificado si `ms_pred` puede importarse sin `dgl`.
- El 114 de 190 de `exp57` es de la versión de ICEBERG que usa el stack hoy, no de la 2.1.

## 6. Estado de las rondas 26 a 31

| Idea | Estado |
|---|---|
| Z-1, castigo por picos no explicados | **Cerrada** por medición de experimentos: 7 de 10 empates exactos |
| Z-2, coste de ruptura vs energía | **Cerrada** con Z-1; además depende de que `collision_energy_ev` no sea rampa |
| Z-3, evidencia diferencial | **Cerrada** por construcción: sin picos exclusivos observados, da 0 |
| Movilidad iónica / CCS | **Cerrada**: el test las excluye a propósito |
| Precomputar puntajes de simulador | **Cerrada**: hay rerun sobre test oculto |
| Instalar ICEBERG 2.1 en Kaggle | **Cerrada salvo imprevisto**: DGL no pasa de cp312 |
| Pesos MassSpecGym por **cobertura** de modo negativo | **Abierta**, y es la que propongo |
| Cobertura ciega a ICE/GL por presupuesto de tiempo | **Abierta**, y es la más barata de todas |
