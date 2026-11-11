# Guía de alquiler de GPU — 10 de noviembre de 2026

Para trabajar las tres competencias con la RTX 5070 Ti local y alquilar una GPU grande solo
cuando haga falta. Los precios se verificaron el 10-nov-2026 en las páginas oficiales y cambian
seguido: antes de una sesión cara, se vuelven a mirar.

## 1. Resumen en 30 segundos

- **Regla:** todo se desarrolla y se depura en tu PC. Se alquila solo cuando el trabajo necesita
  más de 16 GB de VRAM o más de unas 4 horas seguidas de GPU.
- **Proveedor principal:** RunPod. Es prepago: cargas saldo (por ejemplo US$ 25) y lo máximo que
  puedes perder por un descuido es ese saldo.
- **Tu parte:** crear la cuenta, cargar saldo, apretar *Deploy* y *Terminate*.
- **Mi parte (Claude):** todo lo de adentro: conectar, instalar, subir datos, correr, vigilar y
  bajar resultados a tu PC.
- **Presupuesto estimado** para las tres competencias hasta enero: US$ 100–200 en total
  (S/ 370–740), frente a S/ 15 000–20 000 de una 5090 al precio de hoy.

## 2. Tres niveles de cómputo

| Nivel | Qué es | Costo | Para qué |
|---|---|---|---|
| 0 | Notebooks de Kaggle | Gratis, 30 h de GPU por semana | Envíos y pruebas que ya corren en Kaggle |
| 1 | Tu PC nueva: Ryzen 9 9950X, 64 GB, RTX 5070 Ti 16 GB | La luz | Todo el desarrollo, la depuración, los modelos chicos y CASMI completo |
| 2 | GPU alquilada | US$ 0,35–1,80 por hora | Modelos que no entran en 16 GB y evaluaciones largas en paralelo |

## 3. Precios verificados (RunPod, 10-nov-2026)

| GPU | VRAM | US$ por hora (nube comunitaria – nube segura) |
|---|---|---|
| RTX A6000 | 48 GB | 0,33 – 0,59 |
| A40 | 48 GB | 0,35 – 0,59 |
| RTX 4090 | 24 GB | 0,34 – 0,89 |
| RTX 5090 | 32 GB | 0,69 – 1,19 |
| RTX 6000 Ada | 48 GB | 0,74 – 0,99 |
| L40S | 48 GB | 0,79 – 1,09 |
| A100 | 80 GB | 1,19 – 1,79 |
| H100 | 80 GB | 1,99 – 3,99 |
| H200 | 141 GB | 3,59 – 5,29 |

- Se cobra por segundo, sin compromiso.
- Disco: US$ 0,10 por GB al mes con el pod encendido y US$ 0,20 con el pod detenido. Volumen de
  red (el que persiste entre sesiones): US$ 0,07 por GB al mes.
- "Nube segura" son centros de datos de RunPod; "comunitaria" son máquinas de terceros, más
  baratas. Regla: segura siempre que haya credenciales o código que no quieras exponer.
- **La mejor relación para ti es la A6000 o la A40 de 48 GB:** el triple de VRAM que tu 5070 Ti
  por unos S/ 1,30–2,20 la hora.

Otros proveedores:

- **Lambda:** más caro (A6000 US$ 1,09; A100 de 40 GB US$ 1,99; H100 US$ 3,79–4,89; tarifas
  vigentes desde el 16-nov-2026). Su ventaja es que entrega máquinas virtuales completas, donde
  Docker funciona.
- **Vast.ai:** mercado de máquinas de terceros; suele ser lo más barato y tiene modalidad
  "interruptible" (al menos 50 % menos, pero te la pueden quitar). No pude leer sus precios en
  vivo. Solo para cómputo sin credenciales.

## 4. Qué GPU alquilar según la tarea

| Tarea | Dónde | Por qué |
|---|---|---|
| Evaluar Gemma 4 31B cuantizado | 1 GPU de 48 GB (A6000, A40 o L40S) | Los pesos ocupan 16–18 GB y falta sitio para el contexto de 32 768 tokens con varias tareas en paralelo |
| Entrenar un LoRA sobre Gemma 4 31B | 1 A100 o H100 de 80 GB | El modelo base sin cuantizar pesa unos 62 GB |
| Entrenar un LoRA sobre Gemma 4 12B | 1 GPU de 48 GB | |
| Depurar el arnés de Gemma con el modelo 12B | Tu 5070 Ti | El 12B cuantizado ocupa 6–8 GB |
| QLoRA de modelos de 7–8B, clasificadores tipo DeBERTa | Tu 5070 Ti | Entran en 16 GB |
| CASMI | Tu 5070 Ti | Los modelos de R27–R39 usaron como máximo 1,3 GiB |

## 5. Preparación, una sola vez (unos 20 minutos)

Lo que haces tú:

1. Crear la cuenta en runpod.io y activar la verificación en dos pasos.
2. En *Billing*, cargar US$ 25 con tarjeta y **dejar apagada la recarga automática**: así el saldo
   es tu tope de gasto. Antes de pagar, activa en la app de tu banco las compras por internet e
   internacionales (es un cargo en dólares).
3. Avisarme. Yo genero en tu PC una llave SSH y te muestro la parte pública (una línea que empieza
   con `ssh-ed25519`). Tú la pegas en RunPod, en *Settings → SSH Public Keys*. La parte pública no
   es secreta.
4. En *Storage*, crear un *Network Volume* de 60 GB en la misma región donde vas a alquilar
   (unos US$ 4,20 al mes). Ahí quedan guardados los modelos y el entorno entre sesiones.

Lo que hago yo: dejar un script de arranque que instala todo en ese volumen la primera vez, para
que las siguientes sesiones estén listas en unos 5 minutos.

Nunca me pases contraseñas, números de tarjeta ni claves API por el chat: no las necesito.

## 6. Rutina de cada sesión

1. **Tú:** *Pods → Deploy*, eliges la GPU de la tabla, plantilla "RunPod PyTorch", adjuntas el
   Network Volume y *Deploy On-Demand*.
2. **Tú:** me copias la línea "SSH over exposed TCP" que muestra el pod (tiene la forma
   `ssh root@IP -p PUERTO`).
3. **Yo:** me conecto, subo el código y los datos desde tu PC, corro el trabajo, lo vigilo y bajo
   los resultados a tu PC.
4. **Yo:** te aviso cuando los resultados están copiados y verificados.
5. **Tú:** *Terminate* en el pod. El Network Volume se conserva.

Además dejo programado dentro del pod un autoapagado (por ejemplo a las 6 horas) por si los dos
nos olvidamos. Se prueba en la primera sesión.

**Stop y Terminate no son lo mismo.** *Stop* corta el cobro de la GPU pero el disco del pod se
sigue cobrando, al doble. *Terminate* borra el pod y solo queda el Network Volume. Usa siempre
*Terminate*: lo importante vive en el volumen y en tu PC.

## 7. Recetas por competencia

### Gemma 4 Developer Agent (cierra el 2-dic-2026)

Datos del manual oficial del arnés (`HARNESS_README.md`):

- Kaggle evalúa en 4 GPUs L4 (96 GB en total) con vLLM y contexto máximo de 32 768 tokens.
- Modelos permitidos: Gemma 4 de 31B, 12B, e4b y e2b, todos cuantizados.
- **Se permiten adaptadores LoRA** (rango máximo 128, menos de 3 GiB en total): entrenar uno sí es
  un trabajo de GPU grande.
- La evaluación local se hace con `swegemma eval`, con contenedores Docker (2 núcleos y 4 GiB
  cada uno) o con el modo `--sandbox subprocess` para máquinas sin Docker.

Cómo repartir el trabajo:

- **En tu PC, gratis:** editar prompts y configuraciones, depurar el arnés completo con el modelo
  12B y correr tareas sueltas con `--task-id`.
- **Alquilado, para el 31B.** Hay dos formas, y la primera sesión sirve para elegir:
  - A. Todo dentro del pod con `--sandbox subprocess` (los pods de RunPod normalmente no permiten
    Docker).
  - B. La GPU alquilada solo sirve el modelo y el arnés con Docker corre en tu PC, conectados por
    un túnel SSH. Tus 32 hilos y 64 GB alcanzan para 8 contenedores a la vez. Es la forma más
    fiel al entorno de Kaggle; falta confirmar que el arnés acepta un servidor externo.
- **Costo estimado en una A6000:** un subconjunto de 40 tareas, 30–60 minutos, US$ 0,30–0,60. Una
  pasada completa de unas 290 tareas con 6–8 en paralelo, 2–5 horas, US$ 1–3. Son estimados: se
  miden en la primera corrida.
- **Si se entrena un LoRA del 31B:** A100 de 80 GB, entre 3 y 10 horas por adaptador,
  US$ 5–18. También es un estimado.

### CASMI (cierra el 14-dic-2026)

- Todo local. Lo que más ayuda de la PC nueva no es la GPU sino los 16 núcleos, los 64 GB y el
  disco rápido para los procesos largos de CPU, como el catálogo de R35 (8 horas en un hilo).
- Alquilar solo si un entrenamiento supera los 16 GB, cosa que no ha pasado.
- Siguen las reglas del proyecto: nada entrenado con NIST, y cada uso de GPU, cada notebook y
  cada envío lo pides tú.

### Name That LLM (cierra el 14-ene-2027)

- Datos: 2 699 textos de 18 modelos (150 prompts, unas 100 palabras por texto). Hay que decir qué
  modelo escribió cada texto. El test real está oculto.
- Entrenar clasificadores y QLoRA de modelos de 7–8B entra en tu 5070 Ti.
- Alquiler solo para barridos grandes o un modelo de 14B o más (48 GB, US$ 0,35–0,59 la hora).
- Aquí el gasto probable no es GPU sino generar más textos de entrenamiento con las APIs de esos
  modelos, **si las reglas lo permiten**. Hay que leerlas antes.

## 8. Control de gasto

- Prepago sin recarga automática: el saldo es el tope.
- Autoapagado programado en cada pod.
- Costo fijo: el Network Volume de 60 GB, unos US$ 4,20 al mes. Se borra al acabar la temporada.
- Revisar *Billing* una vez por semana.

| Periodo | Para qué | Estimado |
|---|---|---|
| Noviembre – 2 de diciembre | Evaluaciones de Gemma 4 y, si se decide, uno o dos LoRA | US$ 60–120 |
| Hasta el 14 de diciembre | CASMI | US$ 0–30 |
| Hasta el 14 de enero | Name That LLM | US$ 0–40 |

## 9. Seguridad

- Las credenciales de Kaggle y de GitHub no se copian a máquinas alquiladas. Los datos se suben
  desde tu PC por SSH. Si alguna vez conviene bajar algo directo de Kaggle al pod, lo decides tú
  y solo en nube segura.
- Los pesos de Gemma exigen aceptar la licencia con tu cuenta: ese paso lo haces tú.
- Nada de datos ni pesos de NIST, tampoco en la nube.
- Al terminar, siempre *Terminate*.

## 10. Primera sesión de prueba (30 minutos, menos de US$ 1)

1. Tú despliegas una A6000 con el Network Volume.
2. Yo me conecto, verifico la GPU y dejo instalado el entorno en el volumen.
3. Yo sirvo el Gemma 4 12B y corro 3 tareas del arnés para comprobar el circuito completo.
4. Yo pruebo el autoapagado y mido cuánto tarda una tarea, para afinar los estimados de arriba.
5. Yo bajo los resultados a tu PC y te aviso.
6. Tú haces *Terminate* y miras en *Billing* cuánto costó.

## Fuentes

- Precios: runpod.io/pricing (10-nov-2026), lambda.com/pricing (tarifas desde el 16-nov-2026),
  vast.ai/pricing.
- Gemma 4: `HARNESS_README.md` de los datos de la competencia y el notebook público
  "LB 0.22 | 4 config files, no training".
- Name That LLM: `train.csv` y `test.csv` de la competencia.
