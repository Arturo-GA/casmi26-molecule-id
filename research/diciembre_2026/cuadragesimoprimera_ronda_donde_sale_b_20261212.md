# Ronda 41 — De dónde puede salir el segundo final

Fecha: 2026-12-12 (hora de Perú). Hilo: "Averiguar cómo es el test oculto".
Consecuencia práctica de las rondas 37 y 40.

## El perfil que hay que buscar

Las rondas 37 y 40, juntas, definen **exactamente** qué tiene que ser B:

1. Debe **disentir en la primera candidata** de A en bastantes moléculas. La divergencia en la cola
   no sirve (+0,0024 frente a +0,0158).
2. Debe tener un **puntaje público parecido** a A. Un B realmente peor destruye el beneficio
   (+0,0021 con cinco puntos menos de acierto en cabeza).
3. No vale una variante de perilla del mismo pipeline: eso es el mismo envío.

O sea: **otra decisión de cabeza, con la misma calidad aparente.** Eso es un perfil muy concreto, y
hay cosas en el inventario del proyecto que encajan.

## Candidatos que encajan, por orden de encaje

**[dato, del inventario de Kaggle del propio proyecto]**

| Candidato | Público | Por qué encaja o no |
|---|---|---|
| **"LB 0.531 Neural Rank-1 Swap"** | 0,531 | **El mejor encaje con diferencia.** Es un método que cambia explícitamente **la candidata del puesto 1**, que es justo donde está toda la ganancia. Y está a 0,001 de la base, dentro del ruido |
| **"Six-Model Fusion" (0,531) frente a "Twelve-Model Fusion" (0,532)** | 0,531 / 0,532 | Fusiones con **distinto número de modelos**: es razonable que su cabeza difiera en bastantes moléculas, y la diferencia de puntaje es una milésima |
| **`dankuomu/casmi26-iter17mh4mass`** | sin evidencia | Mete candidatas del canal PubChem **desde el rango 4**, dejando los puestos 1-3 intactos. Por la ronda 40, eso es **divergencia en la cola**: casi no sirve como B |
| **Nuestras variantes de VT** (0,531 / 0,530 / 0,529) | medidas | La VT entra por los puestos bajos, así que de nuevo es cola. Y el hilo de experimentos ya cerró el bloque VT |
| **Sin VT** (0,483) | 0,483 | **Descartado por la ronda 37**: casi cinco puntos menos. Un final peor de verdad |
| **El envío saneado** (bloque 1) | ≈ igual | **No puede ser B** (ronda 40): lo que toca está en la cola, así que para el sorteo privado es el mismo envío que A |

## La medición que lo decide, y es de minutos

Para cada candidato a B del que tengamos el `submission.csv` descargado:

```powershell
.venv\Scripts\python.exe herramientas\divergencia_envios.py A.csv B.csv
```

y mirar **solo la primera línea del informe**: *"difieren en la PRIMERA candidata: N (x %)"*.

Lectura, con los números de la ronda 37 traducidos a porcentaje de las 275 moléculas del privado:

| Difieren en la cabeza | Ganancia esperable de tener dos finales |
|---|---|
| < 2 % (menos de 5 moléculas) | +0,002 — tirar el segundo final |
| ~9 % (25 moléculas) | +0,005 |
| ~27 % (75 moléculas) | +0,008 |
| cerca del 100 % | +0,016 (techo) |

**Regla de decisión:** elegir como B el que tenga **el mayor porcentaje de desacuerdo en cabeza**
entre los que estén dentro de una o dos milésimas de A en público. Si ninguno pasa del 10 %, el
segundo final está aportando menos de +0,005 y hay que decirlo claramente en vez de fingir que
tenemos dos tiros.

## Un aviso que vale más que la recomendación

Si al medir resulta que **todos** nuestros envíos descargados difieren en menos del 5 % de las
cabezas, entonces el proyecto tiene **un solo envío** con variaciones cosméticas, y el segundo final
no existe por mucho que se elija bien. En ese caso la única forma de fabricarlo en las horas que
quedan es **cambiar la fuente de la decisión de cabeza**: otro scorer al frente, otra fusión, u otro
criterio de desempate entre las candidatas de la misma fórmula. No es un cambio de perilla, y hay
que saber si hace falta **antes** de gastar el tiempo restante en afinar la perilla.

## Lo que esto NO dice

- **No he medido ninguna divergencia**: no tengo los `submission.csv` en este contenedor. Todo lo de
  arriba es el perfil que hay que buscar y la lista de dónde buscarlo, no un resultado.
- Los nombres y puntajes de los notebooks públicos salen del inventario de Kaggle del propio
  proyecto (`kaggle_recursos_20261212/notas_crudas.md`), recogido por el hilo de Kaggle. Lo de
  "Neural Rank-1 Swap" se apoya en **su título y su descripción**, no en haber leído su código.
- Los porcentajes de la tabla son la traducción de una **simulación** (ronda 37), no medidas.
- Antes de usar cualquier notebook de terceros hay que comprobar su elegibilidad (NIST,
  reproducibilidad, licencia de pesos). Eso no lo cubre esta ronda.
- No se tocó ningún archivo del repositorio ni ninguna submission.
