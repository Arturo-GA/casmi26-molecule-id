# Gasto en RunPod (pods de Claude, nombres `casmi-…`)

Autorización vigente: **150 USD** (Arturo, 2026-11-23, en el chat: «puedes usar 150 dolares igual busca señales si
encuentras algo interesante deposito mas»). El gasto se estima con la tarifa por hora que devuelve RunPod al crear el
pod y el tiempo entre la creación y el cierre verificado; no es una factura. Los pods de Codex (`casmi0501-…`) tienen
su propia autorización y no se cuentan aquí.

| Inicio – fin (UTC) | Pod | GPU | Duración | USD/h | Gasto estimado | Experimento |
|---|---|---|---|---|---|---|
| 2026-11-23 01:38:38 – 02:31:18 | `casmi-ice1` | RTX A5000 24 GB, Secure, disco 40 GB | 52 min 40 s | 0,27 | **0,24 USD** | [ICE-TIMS / FM-TAIL](../../experiments/ice_tims_20261123/RESULTS.txt) |
| 2026-11-23 03:13:09 – 03:38:00 | `casmi-iceft0` | RTX A5000 24 GB, Secure, disco 60 GB | 24 min 51 s | 0,27 | **0,11 USD** | [ICE-FT, humo y calibración](../../experiments/ice_ft_own_20261123/PROTOCOL.txt) |

**Acumulado: 0,35 USD de 150.**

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
