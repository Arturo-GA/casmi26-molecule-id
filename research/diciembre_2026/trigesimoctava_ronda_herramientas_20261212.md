# Ronda 38 — Dos herramientas más, probadas

Fecha: 2026-12-12 (hora de Perú). Hilo: "Averiguar cómo es el test oculto".
Quedan menos de dos días, así que esta ronda son **entregables**, no análisis.

## 1. `herramientas/divergencia_envios.py` — la métrica para elegir los dos finales (F-1)

```powershell
.venv\Scripts\python.exe divergencia_envios.py A.csv B.csv
```

La ronda 37 midió que la ganancia de tener dos finales depende de **en cuántas moléculas difieren**,
y que no existía esa medición en el proyecto. Esto la calcula.

Compara **bajo la clave de la métrica**, no por texto: dos SMILES distintas de la misma molécula
**no** son una diferencia. Informa:

- cuántas moléculas difieren en la **primera candidata**,
- cuántas difieren en el **top-3 en orden**,
- cuántas difieren en el **conjunto del top-25**,
- y el **solapamiento medio** de las listas (Jaccard).

Probado con dos CSV sintéticos: detecta correctamente que `CCO` y `OCC` **no** son una diferencia
(misma clave) y sí lo son `CCN` frente a `CCO`.

## 2. `herramientas/sanear_envio.py` — quitar los puestos muertos (C-11 + C-13)

```powershell
.venv\Scripts\python.exe sanear_envio.py submission.csv submission_saneada.csv
```

**Escribe un archivo nuevo y se niega a sobrescribir si ya existe. El original no se toca.**
Hace tres cosas, y cada una es **ganancia o empate, nunca pérdida** bajo la métrica oficial:

1. **Fragmento mayor.** Una candidata con varios componentes (sal, hidrato) es fallo garantizado:
   el scorer no desala y su filtro cuenta los átomos pesados del contraión (rondas 23 y 30).
   Sustituirla por su fragmento mayor no puede empeorar, porque antes acertaba con probabilidad
   exactamente cero.
2. **Fuera las ilegibles.** Lo que RDKit no puede leer nunca acierta, pero ocupa puesto.
3. **Fuera los duplicados bajo la clave de la métrica**, dejando el primero. Si el primero no
   acierta, el segundo tampoco puede.

Lo que queda **sube de puesto**, que es exactamente el efecto de C-13. **No rellena huecos** (eso es
C-1/C-2 y necesita una fuente de candidatas) y **no reordena nada**. Y nunca deja una fila vacía,
porque eso tumba el envío entero.

Probado sobre un CSV con una sal (`CC(=O)[O-].[Na+]`), un duplicado bajo la clave, dos cadenas
ilegibles y una fila que es solo basura: sustituye la sal por su fragmento, retira los tres puestos
muertos, y en la fila que se quedaría vacía **conserva la candidata original** en vez de vaciarla.
La salida pasa después por `validar_envio.py` sin ningún FATAL.

Nota: el fragmento mayor de una sal sódica deja el anión (`CC(=O)[O-]`). Es correcto: la ronda 23
midió que **la carga por sí sola no cambia la clave** (benzoato anión = ácido benzoico) y el código
oficial lo dice explícitamente (*"protomers / charge variants … share an InChIKey14"*). No hace falta
neutralizar, y añadir ese paso solo añadiría una forma de fallar.

## Orden recomendado de uso

1. `sanear_envio.py submission.csv submission_saneada.csv`
2. `validar_envio.py submission_saneada.csv data\sample_submission.csv`
3. Si el paso 1 informa muchas filas con menos de 25 candidatos, entonces C-1/C-2 (rellenar la cola)
   y volver a validar.
4. Para elegir los finales: `divergencia_envios.py` entre los candidatos a final.

## Lo que esto NO es

- **No he ejecutado nada de esto contra una submission real**: no las tengo en este contenedor.
  Lo que está probado es el comportamiento del código sobre casos sintéticos construidos a propósito.
- `sanear_envio.py` **no mejora el modelo**: recupera puestos desperdiciados. Cuánto vale depende de
  cuántos haya, que es lo que el propio informe del script dice al correrlo.
- Ninguno de los dos toca el repositorio, el pipeline, ni envía nada a Kaggle.
