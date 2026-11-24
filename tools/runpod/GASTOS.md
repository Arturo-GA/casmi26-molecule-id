# Gasto en RunPod (pods de Claude, nombres `casmi-…`)

Autorización vigente: **150 USD** (Arturo, 2026-11-23, en el chat: «puedes usar 150 dolares igual busca señales si
encuentras algo interesante deposito mas»). El gasto se estima con la tarifa por hora que devuelve RunPod al crear el
pod y el tiempo entre la creación y el cierre verificado; no es una factura. Los pods de Codex (`casmi0501-…`) tienen
su propia autorización y no se cuentan aquí.

| Inicio – fin (UTC) | Pod | GPU | Duración | USD/h | Gasto estimado | Experimento |
|---|---|---|---|---|---|---|
| 2026-11-23 01:38:38 – 02:31:18 | `casmi-ice1` | RTX A5000 24 GB, Secure, disco 40 GB | 52 min 40 s | 0,27 | **0,24 USD** | [ICE-TIMS / FM-TAIL](../../experiments/ice_tims_20261123/RESULTS.txt) |
| 2026-11-23 03:13:09 – 03:38:00 | `casmi-iceft0` | RTX A5000 24 GB, Secure, disco 60 GB | 24 min 51 s | 0,27 | **0,11 USD** | [ICE-FT, humo y calibración](../../experiments/ice_ft_own_20261123/PROTOCOL.txt) |
| 2026-11-23 06:52:28 – 14:30:38 | `casmi-iceval1` | RTX 4090 24 GB, Secure, disco 40 GB | 7 h 38 min | 0,89 | **6,80 USD** | [banco FRIGID](../../experiments/frigid_bench_20261123/PROTOCOL.txt), evaluaciones de ICE-FT y MIST sin afinar. Plazo 11:28 UTC; esta PC estuvo sin red de ~08:45 a 14:30 y el guardián no pudo cerrarlo hasta entonces (≈2,7 USD de más) |
| 2026-11-23 16:08:56 – 16:11 (cierre propio; recibo 16:12:05) | `casmi-dmtest1` | RTX 4090 24 GB, Secure, disco 20 GB | 3 min | 0,89 | **0,05 USD** | Prueba del apagado propio: el pod se terminó a sí mismo 75 s después de armarlo |
| 2026-11-23 06:33:22 – 21:06:28 | `casmi-iceft1` | RTX 3090 24 GB, Secure, disco 80 GB | 14 h 33 min | 0,50 | **7,28 USD** | [ICE-FT](../../experiments/ice_ft_own_20261123/RESULTS.txt) (afinado mixto de ICEBERG, 14 épocas), [MIST-FT](../../experiments/mist_ft_20261123/RESULTS.txt) (dos brazos, mezclas y bancos), votante sobre el panel R10b y [FRIGID adenda C](../../experiments/frigid_bench_20261123/RESULTS.txt). Cierre desde esta PC con todo traído; el apagado propio estaba armado para 12 min después |
| 2026-11-23 22:53:10 – 2026-11-24 03:30:23 | `casmi-gins1` | RTX 4090 24 GB, Secure, disco 60 GB | 4 h 37 min | 0,89 | **4,11 USD** | [GEN-INSERT](../../experiments/gen_insert_20261123/RESULTS.txt): FRIGID sobre el panel R10b (1.520 filas), listas de enveda-180 en timsTOF (956), escala de muestras (240 + 320 filas con 256 muestras) y cuatro ensayos de la celda del notebook en un entorno como el de Kaggle. Cierre desde esta PC con todo traído (3.036 filas, 0 errores); el apagado propio estaba armado para 21 min después |

**Acumulado cerrado: 18,59 USD de 150.** Sin pods encendidos al 2026-11-24 03:30 UTC.

## Lo aprendido en el primer uso real

- Crear el pod y tener SSH directo tarda menos de un minuto; instalar el entorno, 32 s. El pod trae 96 núcleos y
  503 GB de RAM compartidos: el trabajo ligado a CPU se puede paralelizar.
- Los datasets públicos de Kaggle se bajan en el pod con el cliente oficial `kagglehub`, sin credenciales (212 MB en
  10 s). Con `curl` sin agente de usuario el mismo punto de descarga responde 404.
- La imagen oficial de PyTorch gestiona Python a nivel de sistema: `pip install --break-system-packages`.
- Los pasos remotos se envían como archivo `.sh` (`transport.ps1 push` y luego `run "bash /workspace/x.sh"`): las
  comillas anidadas dentro de `-Remote` se pierden entre PowerShell y ssh. Convertir a saltos de línea LF antes.
- `tar` desde Windows guarda dueños que no existen en el pod: extraer con `--no-same-owner`.
- Subir desde esta PC al pod fue rápido (9 MB en 4 s); el límite de ~0,27 MB/s es hacia Kaggle, no hacia RunPod.
- Esta PC tuvo dos cortes de red de 1–3 min: el pod sigue vivo y el guardián reintenta. Traer los resultados en
  cuanto estén (un `tar` por trabajo terminado) para no depender de la conexión al final.
- Trabajos largos: lanzarlos con `nohup … &` y una cola que deja un `timing.json` por trabajo; consultar con un
  `status.sh` corto. El pod se termina en cuanto la cola acaba y los resultados están en esta PC.

## Lo aprendido el 23-nov (corte de red de casi seis horas)

- Esta PC perdió la resolución de nombres de ~08:45 a 14:30 UTC. El guardián local reintentó cerrar `casmi-iceval1`
  cada 15 s durante tres horas (728 intentos) y lo logró en cuanto volvió la red: el cierre verificado funciona, pero
  **depende de la red de esta PC**. Se perdió lo que no se había traído (resto del banco FRIGID, evaluaciones de
  referencia de ICEBERG) y se pagaron ~2,7 USD de más.
- Segunda línea, **VERIFICADA de principio a fin el 23-nov 16:11 UTC** con un pod de prueba (`casmi-dmtest1`: armado
  con plazo de 75 s, a los dos minutos la API respondía 404): **el pod se apaga solo**. El primer proceso del contenedor
  tiene una identidad limitada a ese pod; [deadman.sh](deadman.sh) la lee sin imprimirla y, al llegar la hora escrita
  en `/workspace/DEADLINE` (se reescribe para extender), llama a la API GraphQL de RunPod (`podTerminate` sobre sí
  mismo). Comprobado sin efectos el 23-nov 16:05 UTC: con esa identidad el pod LEE su propio estado por GraphQL
  (HTTP 200); en cambio `runpodctl` con ella responde «Unauthorized» (la primera versión del script usaba
  `runpodctl remove pod` y no habría funcionado). Arrancarlo en cada pod nuevo justo después de crear el pod.
- El apagado propio va con una hora POSTERIOR a la del guardián: si hay red, manda el guardián (y da tiempo a traer
  resultados); si no la hay, el pod no pasa de la hora de respaldo.
- Traer cada resultado en cuanto existe sigue siendo la única defensa contra perderlo: el bucle `auto_pull.sh`
  estuvo vivo pero sin red. Los resultados chicos (npz, jsonl) se traen a mano al terminar cada etapa.
- `pod.ps1 create` mostraba «HTTP 400» sin texto (PowerShell 5.1 consume el cuerpo del error): ahora muestra el
  mensaje. A las 14:45 UTC no había capacidad en la nube segura para ninguno de doce tipos de GPU probados; el
  afinado de MIST se lanzó en el pod que ya estaba encendido (256 núcleos, 15 GB de GPU libres).
- Una sesión `ssh` que lanza trabajos con `nohup … &` puede quedarse abierta aunque todo esté redirigido: no afecta
  al trabajo remoto; cortar la sesión local.
- Cuidado con `pkill -f patrón` escrito en la línea de `ssh`: el patrón también coincide con el shell remoto que
  ejecuta esa línea y lo mata (código 255). Enviar un archivo (`deadman_restart.sh`) y excluir el propio PID.
- La copia automática de checkpoints (`experiments/ice_ft_own_20261123/auto_pull.sh`) NO copió nada hasta las 16:33
  UTC: Git Bash reescribe los argumentos que parecen rutas POSIX absolutas (`/workspace/x` pasó a
  `C:/Program Files/Git/workspace/x`) y `scp` fallaba en silencio dentro del bucle. Corregido con
  `MSYS_NO_PATHCONV=1`. Lección: mirar `pull.log` y la fecha del archivo traído en la primera vuelta de cualquier
  bucle de copia, no solo que el bucle siga vivo.
- [end_when_done.sh](end_when_done.sh): dentro del pod, adelanta la hora del apagado propio a 30 min después de que
  la cadena escriba su marca de fin, para no pagar un pod ocioso hasta el plazo original.
