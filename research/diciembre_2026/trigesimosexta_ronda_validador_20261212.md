# Ronda 36 — Un validador de envío escrito contra el código oficial del scorer

Fecha: 2026-12-12 (hora de Perú). Hilo: "Averiguar cómo es el test oculto".
**Entregable, no informe:** `/mnt/project-files/investigacion/herramientas/validar_envio.py`

## Qué es

Con el código del scorer oficial a la vista (ronda 30), las comprobaciones que hay que pasar antes
de enviar dejan de ser una lista de buenas prácticas y pasan a ser una lista cerrada. Este script
las implementa todas. **No modifica nada: solo informa.**

```powershell
.venv\Scripts\python.exe validar_envio.py submission.csv data\sample_submission.csv
```

Devuelve código de salida 1 si hay algún **FATAL**, así que se puede encadenar antes de un `submit`.

## Lo que comprueba, y de dónde sale cada comprobación

**FATAL — el envío falla o pierde puntos en silencio:**

| Comprobación | De dónde sale |
|---|---|
| Faltan columnas `molecule_id` o `smiles` | `raise ParticipantVisibleError(f'Missing columns: {required}')` |
| Envío vacío | `'Submission is empty'` |
| Nulos en las columnas obligatorias | `submission[required].isna().any().any()` |
| `molecule_id` repetidos | `'Each molecule_id must appear exactly once'` |
| **Alguna fila con la lista de candidatos vacía** | `if not parsed: raise ParticipantVisibleError('No guesses for molecule_id …')` — **tumba el envío entero** |
| Más de 25 candidatos **después** de descartar vacíos | `if len(parsed) > max_rank` |
| **Falta algún `molecule_id` del `sample_submission.csv`** | El promedio se toma sobre las filas de la **solución**, no del envío: una molécula que falte **cuenta cero y Kaggle no avisa** |

**AVISO — puestos desperdiciados (no tumban nada, pero cuestan MRR):**

- Candidatas con **varios componentes** (`.` en el SMILES: sales, hidratos): fallo garantizado,
  porque no hay desalado y el filtro de átomos pesados cuenta el contraión (rondas 23 y 30).
- Candidatas que **RDKit no puede leer**: el scorer las cuenta como no-acierto, pero ocupan puesto.
- Candidatas **duplicadas bajo la clave de la métrica** (quitando estereo y canonicalizando
  tautómeros): el segundo y los siguientes son puesto muerto (rondas 28 y 30).
- Candidatas con **espacio interno**: RDKit lee `"CCO ethanol"` como etanol con un nombre pegado, o
  sea que **parsea** y la contaminación pasa desapercibida (ronda 30).
- Filas con **menos de 25 candidatos**: hay hueco para rellenar (C-1/C-2, ronda 20).
- Filas con **entradas vacías**: se informa pero **no es un error**; el scorer las descarta antes de
  comprobar el tope, así que vaciar puestos muertos es válido (C-13, rondas 29 y 30).

Y al final imprime **las diez filas con más puestos muertos**, con la posición de cada uno, que es
justo lo que hace falta para decidir si vaciar paga (la ganancia depende de si el puesto muerto
estaba **por encima** de la respuesta, ronda 28).

## Probado

Lo ejecuté contra un CSV sintético que contiene a propósito cada fallo: un `molecule_id` que falta,
un duplicado bajo la clave (`CCO` y `OCC`), una sal (`CC(=O)[O-].[Na+]`), una cadena ilegible, un
SMILES con nombre pegado (`CCO ethanol`) y una entrada vacía. **Detecta los seis**, marca el que
falta como FATAL y sale con código 1.

Nota: el script **avisa si la versión de RDKit no es 2026.03.3**, porque la canonicalización de
tautómeros cambia entre versiones y esa es la que fija el scorer. En la máquina de Arturo hay que
llamarlo con `.venv\Scripts\python.exe`.

## Lo que esto NO es

- **No es una mejora de puntaje.** Es una red de seguridad: impide perder la medalla por un error
  de formato y mide dónde se están desperdiciando puestos.
- **No lo he ejecutado contra ninguna submission real**: no las tengo en este contenedor. Las
  comprobaciones están probadas contra un caso sintético, no contra los datos de la competencia.
- No implementa el cálculo del MRR (no tenemos la solución), solo las validaciones y la auditoría
  de puestos.
- No se tocó ningún archivo del repositorio ni ninguna submission.
