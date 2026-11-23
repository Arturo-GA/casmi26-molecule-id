# RunPod para CASMI 2026

Referencia leída de la documentación oficial el 23-nov-2026 (docs.runpod.io, API REST v2, página de precios del
12-nov). El cliente [rp.py](rp.py) está probado solo en modo de ensayo: en esta máquina no hay clave configurada.

## Qué hay que hacer una sola vez (Arturo)

1. En la consola de RunPod, crear una clave de API con permisos de pods y catálogo.
2. Guardarla como variable de entorno de usuario, en una terminal propia (no en el chat ni en el repositorio):

   ```powershell
   [Environment]::SetEnvironmentVariable('RUNPOD_API_KEY', 'PEGAR_AQUI_LA_CLAVE', 'User')
   ```

3. Para copiar archivos hace falta una clave SSH registrada en la cuenta (Settings → SSH public keys). Claude puede
   generar una dedicada en esta máquina si Arturo lo autoriza; la parte pública se pega en la consola.

## Cómo se usa

```powershell
# precios y disponibilidad en vivo (GPU de 16 GB o más)
.venv\Scripts\python.exe -I -X utf8 tools\runpod\rp.py gpus
# ensayo: imprime la petición y el costo máximo, no crea nada
.venv\Scripts\python.exe -I -X utf8 tools\runpod\rp.py create --name casmi-job --gpu "NVIDIA GeForce RTX 4090" --image runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404 --hours 2 --price 0.34
# crear de verdad: añadir --yes; después get <id> hasta RUNNING, trabajar por SSH directo y terminate <id> --yes
.venv\Scripts\python.exe -I -X utf8 tools\runpod\rp.py reap --yes     # termina los pods que pasaron su plazo
```

Cada pod creado queda en `pods_ledger.json` con su plazo. RunPod no documenta apagado automático por tiempo: hay que
ejecutar `reap` o `terminate`. Sin `--yes` nada se crea ni se borra.

## Lo que importa para no gastar de más

| Tema | Dato |
|---|---|
| Facturación | Por segundo en cómputo y disco; hace falta saldo para una hora de la configuración elegida |
| Pod detenido | No cobra GPU, pero el volumen sigue costando (0,20 USD/GB·mes) y el disco del contenedor se borra |
| Pod terminado | Se borra todo salvo un volumen de red (0,07 USD/GB·mes, solo en Secure Cloud y atado a un centro de datos) |
| Saldo en cero | Detiene los pods; los que no tienen volumen de red se eliminan |
| Community frente a Secure | Community es más barato; no garantiza IP pública (sin ella no hay scp) ni admite volúmenes de red |
| SSH | El modo proxy solo da terminal; scp y rsync necesitan el modo directo (`22/tcp` expuesto e IP pública) |
| Nombres de GPU en la API | Nombre completo, por ejemplo `NVIDIA GeForce RTX 4090`; el resto se lee con `gpus` |

Precios por hora de la página oficial (Community / Secure): RTX A5000 24 GB 0,16 / 0,27; RTX 3090 0,22 / 0,50;
RTX 4090 0,34 / 0,89; RTX 5090 32 GB 0,69 / 1,39. Con 15 USD: unas 44 h de 4090 o 93 h de A5000 en Community.

No confirmado en la documentación: pods interrumpibles (spot), el nombre exacto de la variable para una clave SSH por
pod y si un volumen de red se puede adjuntar después de crear el pod.

## Cuándo conviene y cuándo no

- **No hace falta** para entrenar los modelos propios: en la RTX 5070 Ti local un modelo completo tarda 10–17 min.
- **Sí conviene** para correr la tubería pública 0.501 sobre bancos de más de mil moléculas sin depender del cupo de
  Kaggle (30 h de GPU por semana, 2 sesiones, ~5 h 20 min por 400 moléculas). Un pod baja los datasets públicos de
  Kaggle en minutos por red de centro de datos; esta máquina sube a ~0,27 MB/s, así que hay que evitar subir
  archivos grandes desde aquí.
- **Límite que no se salta:** las credenciales de Kaggle de Arturo no se copian a una máquina alquilada. Los datasets
  públicos se bajan sin credenciales (kagglehub); los datos de la competencia y los datasets privados no. Para un
  banco basta subir las consultas del panel, que pesan poco.

El encargo concreto está en [docs/PROMPTS_CODEX_20261123.md](../../docs/PROMPTS_CODEX_20261123.md), Prompt 3.
