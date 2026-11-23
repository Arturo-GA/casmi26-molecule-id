# RunPod para CASMI 2026

Acceso: la cuenta existente de Arturo. Codex dejó la credencial cifrada para el usuario de Windows en
`%LOCALAPPDATA%\Runpod\kaggle-gpu.key`; los scripts la cargan en memoria con PowerShell y nunca la imprimen ni la
escriben. Comprobado el 23-nov-2026: la clave lista pods (0 en la cuenta); no tiene permiso para el catálogo de
precios (`/v2/catalog/gpus` devuelve 403) ni para la API GraphQL (401).

Los scripts [pod.ps1](pod.ps1) y [transport.ps1](transport.ps1) adaptan el patrón que Codex ya usó en otro proyecto
(clave SSH por experimento, recibo con hora límite, proceso guardián, comprobación del nombre antes de borrar) y
funcionan en el PowerShell 5.1 de esta máquina. Primer uso real el 23-nov-2026 (pod `casmi-ice1`): crear, SSH, copiar,
ejecutar, traer resultados, terminar y verificar funcionaron; lo aprendido está en [GASTOS.md](GASTOS.md).

## Regla de gasto

Tope autorizado por Arturo el 23-nov-2026: **150 USD** para los pods de este flujo; el gasto real se anota en
[GASTOS.md](GASTOS.md) al cerrar cada pod. Cada alquiler se estima antes con los precios públicos y lleva `-Minutes` y
`-MaxHourly`. No se consulta el saldo por API. No se tocan pods de otros experimentos: los scripts solo aceptan nombres
`casmi-…` y solo borran el pod cuyo nombre coincide con el recibo (los de Codex se llaman `casmi0501-…`).

## Uso

```powershell
powershell -ExecutionPolicy Bypass -File tools\runpod\pod.ps1 list
# ensayo: muestra el plan y el techo de costo, no crea nada
powershell -ExecutionPolicy Bypass -File tools\runpod\pod.ps1 create -Name casmi-smoke -Gpu "NVIDIA RTX A5000" -Minutes 30 -MaxHourly 0.35
# alquilar de verdad: lo mismo con -Yes
powershell -ExecutionPolicy Bypass -File tools\runpod\pod.ps1 status -Name casmi-smoke
powershell -ExecutionPolicy Bypass -File tools\runpod\transport.ps1 run  -Name casmi-smoke -Remote "nvidia-smi"
powershell -ExecutionPolicy Bypass -File tools\runpod\transport.ps1 push -Name casmi-smoke -Local C:\ruta\archivo -Remote /workspace/archivo
powershell -ExecutionPolicy Bypass -File tools\runpod\transport.ps1 pull -Name casmi-smoke -Remote /workspace/salida.json -Local C:\ruta\salida.json
powershell -ExecutionPolicy Bypass -File tools\runpod\pod.ps1 terminate -Name casmi-smoke
```

Qué hace `create -Yes`: comprueba que no haya recibo ni pod con ese nombre; genera una clave SSH del experimento en
`%LOCALAPPDATA%\Runpod\casmi-ssh\` (fuera del repositorio) y pasa la parte pública al pod; guarda el recibo en
`tools\runpod\runs\<nombre>\pod.json`; lanza un proceso guardián que termina el pod al vencer `-Minutes`; y cierra el
pod en el acto si RunPod cobra más que `-MaxHourly`. `terminate` verifica que el pod ya no existe y escribe
`released.json`.

## Procedimiento de un experimento

1. Preparar y probar el trabajo en local con datos mínimos; empaquetar solo lo necesario (esta máquina sube a
   ~0,27 MB/s: nada de archivos grandes desde aquí; los datasets públicos se bajan en el pod).
2. Confirmar el precio en la página pública de RunPod y estimar duración y costo; pedir el tope a Arturo.
3. `create -Yes` con `-Minutes` y `-MaxHourly` ajustados; esperar `status` = RUNNING con SSH directo.
4. Ejecutar; traer registros, checkpoints y resultados con `pull` **antes** de terminar.
5. `terminate` y comprobar con `list` que la cuenta queda sin pods del experimento. Anotar el gasto real.

## Lo que importa para no gastar de más

| Tema | Dato (documentación oficial, leída el 23-nov) |
|---|---|
| Facturación | Por segundo en cómputo y disco; hace falta saldo para una hora de la configuración elegida |
| Pod detenido | No cobra GPU, pero el volumen sigue costando y el disco del contenedor se borra: aquí se termina, no se detiene |
| Apagado por tiempo | RunPod no lo ofrece: lo hace el guardián local. **Si esta PC se apaga, el guardián no corre**: no dejar un pod vivo al apagar |
| Community frente a Secure | Community es más barato pero no garantiza IP pública (sin ella no hay scp); por defecto se usa Secure |
| Precios por hora (página del 12-nov, Community / Secure) | RTX A5000 24 GB 0,16 / 0,27 · RTX 3090 0,22 / 0,50 · RTX 4090 0,34 / 0,89 · RTX 5090 0,69 / 1,39 |
| Disponibilidad | No se puede consultar con esta clave; se sabe al crear (si no hay, RunPod devuelve error y no se cobra) |

## Cuándo conviene

- No hace falta para entrenar los modelos propios: en la RTX 5070 Ti local un modelo completo tarda 10–17 min.
- Conviene para trabajos Linux con GPU que no caben en Kaggle (cupo de 30 h por semana, 2 sesiones) o que necesitan
  bajar muchos datos públicos: por ejemplo, correr la tubería pública sobre bancos grandes.
- Las credenciales de Kaggle de Arturo no se copian a una máquina alquilada.
