# Ronda 30 — El scorer oficial leído de primera mano (código completo)

Fecha: 2026-12-12 (hora de Perú). Hilo: "Averiguar cómo es el test oculto".
**Sustituye la evidencia de segunda mano de las rondas 26 y 29.**

## Cómo se consiguió

Las páginas de código de Kaggle se renderizan con JavaScript y el cuaderno vive dentro de un
`iframe`, así que `WebFetch` solo devolvía la cabecera de metadatos (lo intenté tres veces).
Abriendo la página en el navegador en la nube y pidiendo el subárbol del `iframe` sale el
**código fuente completo, 14.183 caracteres**: `kaggle.com/code/metric/casmi-mean-reciprocal-rank`,
versión 14 de 14, Apache-2.0, 27 s de ejecución, autor "Kaggle Competition Metrics" con `inversion`
de editor. Ya no es una transcripción: es el código.

## Lo que CONFIRMA (y ya estaba bien)

- **El orden de la clave.** `MolFromSmiles` → `RemoveStereochemistry` → `TautomerEnumerator().Canonicalize`
  → `MolToInchiKey(...)[:14]`. El propio docstring explica por qué: truncar a 14 ya descarta el
  bloque estereo, **pero la canonicalización corre antes**, y `TautomerEnumerator` no mueve un doble
  enlace cuya posición fija un estereocentro vecino. Quitar el estereo primero es lo que hace que la
  promesa de "la estereoquímica es gratis" se cumpla de verdad. `tools/metric_key.py` es correcto.
- **Excepciones** `(ValueError, RuntimeError, TypeError)` → `None` → no acierto. Una SMILES rota no
  tumba el scoring, simplemente no casa.
- **Sin desalado, sin `LargestFragmentChooser`, sin neutralizar.** Confirmado por ausencia en el
  código. Un contraión añade átomos pesados → falla la puerta → fallo seguro (ronda 23).
- **La solución admite varias SMILES aceptadas por molécula, separadas por coma** (`accept_smiles.split(',')`),
  y el bucle **rompe en el primer acierto**: repetir el candidato correcto no suma nada.
- **La puerta de composición de átomos pesados NO libera puestos** (ronda 29, punto 1). El código es
  `if gate_keys[guess] not in accept_keys: continue`, y `rank` viene de `enumerate(..., 1)`:
  el `continue` salta al siguiente candidato **sin comprimir la posición**. Es solo un atajo para no
  pagar la canonicalización cara. El docstring lo dice explícitamente: *"with no change to any
  score"*. Y aclara por qué la puerta cuenta átomos pesados y no la fórmula completa: los
  **protómeros y zwitteriones** comparten InChIKey14 pero difieren en H y en carga, así que una
  puerta por fórmula los rechazaría mal.

## Lo que CORRIGE de la ronda 29

**La cautela del tope de 25 era innecesaria.** El código hace, en este orden:

```python
parsed = [candidate.strip() for candidate in str(raw_guesses).split(';')]
parsed = [candidate for candidate in parsed if candidate]
if not parsed: raise ParticipantVisibleError(f'No guesses for molecule_id {molecule_id}')
if len(parsed) > max_rank: raise ParticipantVisibleError(...)
```

El tope se comprueba **después** de descartar los vacíos. O sea que **vaciar puestos no puede hacer
saltar el límite**, y de hecho se podrían escribir más de 25 campos si sobran vacíos. Para el envío
seguro conviene no apurar eso, pero la cautela 1 de la ronda 29 queda retirada.

**La cautela 2 sube de categoría.** Dejar una fila entera vacía no es un problema de validación
nuestra: `if not parsed: raise ParticipantVisibleError('No guesses for molecule_id …')`
**tumba el envío completo**. Hay que dejar siempre al menos un candidato por fila.

## Lo que es NUEVO

1. **El promedio se toma sobre las filas de la SOLUCIÓN, no sobre las del envío.**
   `for mol_id, (acceptable, accept_keys) in sol_dict.items(): ... scores.append(ap)`.
   Una molécula que esté en la solución y falte en el envío **cuenta como cero** (`.get(mol_id, [])`
   devuelve lista vacía). Los `molecule_id` desconocidos solo se **imprimen**, no dan error.
   Consecuencia: **nunca omitir filas**. Si una molécula falla en el pipeline, hay que escribirla
   igual con lo que haya.
2. **`molecule_id` duplicado → error** (`'Each molecule_id must appear exactly once'`), y
   **NaN en `molecule_id` o `smiles` → error**. La validación previa del proyecto ya cubre las dos.
3. **A cada candidato se le aplica `.strip()`**, así que los espacios al principio y al final son
   inofensivos. Pero el comentario del código avisa de algo que no se puede hacer: **no se puede
   partir por espacios**, porque RDKit lee `"CCO ethanol"` como etanol con un nombre pegado. Una
   SMILES con un nombre detrás **sí parsea**, y por tanto una contaminación de ese tipo pasaría
   desapercibida.
4. **El punto y coma es seguro como separador**: RDKit rechaza `"CCO;CC(=O)O"`, así que partir por
   `;` no puede cortar una SMILES legítima por la mitad.
5. **La prueba de regresión del propio scorer** usa `C=C(C)C1CCC2CCC(=O)C=C2C1` contra su versión
   con `[C@@H]`: antes de quitar el estereo primero daban UMCVTKGFWFSNGJ y PUSIBJUZNMNGHT y la
   consulta puntuaba 0,0 en vez de 1,0. Es exactamente el mecanismo que medí en la ronda 26 con
   testosterona, progesterona y androstenodiona (enona Δ⁴-3): **las enonas con estereocentro vecino
   son la familia donde esto muerde**, y el anfitrión lo sabe y lo arregló.
6. **`max_rank` es un parámetro del metric, por defecto 25, "fijado en la página de la
   competencia"**. Lo damos por 25, pero no está en el código.
7. **Una SMILES de la solución que no parsee es `HostVisibleError`**, no un cero: el anfitrión se
   protegió de que una clave corrupta se lea como puntaje bajo.

## Estado de las propuestas tras esta ronda

- **C-12 y "vaciar puestos muertos" (ronda 29) quedan confirmados de primera mano** y sin la
  cautela del tope. Siguen siendo Δ ≥ 0 por construcción.
- **Nueva comprobación obligatoria antes de enviar: que el `submission.csv` tenga una fila por cada
  `molecule_id` del `sample_submission.csv`, y ninguna con la lista vacía.** Omitir una fila es un
  cero garantizado; dejarla vacía tumba el envío entero.
- No se tocó ningún archivo del repositorio ni ninguna submission. La página se abrió en modo
  lectura, sin sesión iniciada.
