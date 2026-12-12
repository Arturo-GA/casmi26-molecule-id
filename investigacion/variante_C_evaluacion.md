# Variante C de Codex («calibrada en GNPS») — evaluación independiente

**Fecha:** 2026-12-12 · **CPU**, sobre nuestro replay congelado. Sin GPU y sin envío.

Medido con **nuestra** clave métrica (`p7.mk`) y **nuestras** etiquetas, no con las cifras de Codex.
Fuente de C: `investigacion/codex/laboratorio/panel607_cartera_notebook.csv` (607 listas).

## Recomendación en una línea

**C es la mejor segunda final medida hasta ahora: bate a A y a B en el panel limpio (+0,0528 y
+0,0373), pasa el control de fuga, y su única debilidad seria no aparece en nuestros paneles
timsTOF — pero cambia 109 cabezas, así que es una apuesta mayor que B.**

## 1. Medición

MRR@25 por subconjunto:

| Subconjunto | n | A (0,532) | B (sin STRAT) | **C** |
|---|---:|---:|---:|---:|
| **limpias** | 357 | 0,44106 | 0,45660 | **0,49386** |
| np250 (control) | 250 | 0,93603 | 0,94370 | 0,94141 |
| ciead | 200 | 0,46487 | 0,48340 | **0,53401** |
| rypar | 43 | 0,27789 | 0,27789 | **0,28672** |
| myco (timsTOF) | 51 | 0,38164 | 0,39391 | **0,42060** |
| mfsa | 40 | 0,63651 | 0,64567 | **0,64581** |
| mycoext (timsTOF) | 23 | 0,33088 | 0,36792 | **0,43009** |

Contra A, con IC bootstrap pareado por molécula (4 000 remuestreos) y cabezas ganadas/perdidas:

| Subconjunto | n | ΔMRR de C vs A | IC95 | cabezas |
|---|---:|---:|---|---|
| **limpias** | 357 | **+0,05280** | **[+0,02995, +0,07634]** | **gana 36, pierde 13** |
| np250 | 250 | +0,00538 | [−0,01093, +0,02186] | gana 9, pierde 7 |
| ciead | 200 | +0,06914 | [+0,03608, +0,10399] | gana 24, pierde 6 |
| rypar | 43 | +0,00884 | [−0,00912, +0,03056] | gana 0, pierde 0 |
| myco | 51 | +0,03896 | [−0,03360, +0,11188] | gana 6, pierde 4 |
| mfsa | 40 | +0,00931 | [−0,06351, +0,08786] | gana 3, pierde 3 |
| mycoext | 23 | +0,09922 | [+0,01371, +0,20212] | gana 3, pierde 0 |

Para comparar, B contra A en las limpias: +0,01555 [+0,00843, +0,02343], 4 cabezas ganadas y 0
perdidas. **C gana más que B, y es el único con intervalo claramente positivo en los dos paneles de
mayor peso (ciead y mycoext).** Ningún panel sale negativo en la estimación puntual.

**Atención especial a timsTOF, que era el aviso de Codex:** en nuestros dos paneles timsTOF C **no
empeora**, mejora — myco +0,039 (IC cruza el cero) y mycoext +0,099 (IC positivo, 3 cabezas ganadas y
ninguna perdida). El desastre que Codex describe (−0,09, gana 1 y pierde 17) es **contra B′** y en una
réplica técnica de 96 identidades históricas, no contra A ni en nuestro panel. **Son dos cosas
distintas y conviene no confundirlas:** C es mejor que A en timsTOF, lo que no dice nada sobre si es
mejor que B′ ahí.

**Un dato que hay que mirar con desconfianza y que no sé explicar:** `panel607_cartera_notebook.csv`
y `panel607_cartera_sin_MT8.csv` dan **exactamente las mismas cifras en los siete subconjuntos**, hasta
el quinto decimal. Si MT8 no cambia ni un rango recíproco en 607 moléculas, o su efecto es nulo en
este panel o las dos salidas son el mismo cálculo. No es un problema para C, pero **el notebook que
se envíe debería aclararlo** antes de atribuir nada a MT8.

## 2. Fuga — pasa

Según `CARTERA_CALIBRADA.md`, el ajuste usó **238 grupos de isómeros del panel GNPS384**, con
predicción fuera del pliegue separada por esqueleto molecular, y GNPS128 reservado para transferencia.
Crucé las claves del panel de calibración contra las verdades del panel:

- claves distintas en la calibración: **9 288**
- solape con las **357 limpias**: **1**
- solape con np250: 6

**Una sola molécula de 357.** El +0,0528 no es un número ajustado sobre lo que mide. Dos salvedades
honestas: el solape se calcula contra el **conjunto de candidatas** del panel GNPS384, que es lo que
los archivos guardan, no contra la lista exacta de los 238 grupos usados para ajustar; y el propio
Codex advierte que **CASMI607 se ha usado para evaluar otros experimentos del proyecto**, así que hay
sesgo de selección acumulado por reutilizar el mismo panel — eso afecta igual a A, B y C, y no es una
fuga de C.

## 3. Cumplimiento

La calibración usa **GNPS**, un repositorio público de espectros, a través de dos paneles construidos
dentro del proyecto (`contraste_centrado_GNPS384_candidatas.parquet` y el de 128). Esos archivos
contienen solo `molecule_id`, `smiles` y columnas de puntuación: **no llevan ninguna columna de
procedencia de biblioteca**, así que desde aquí puedo afirmar qué se usó, pero **no auditar la
composición interna de GNPS**.

Busqué «nist» en toda la carpeta del laboratorio: **ninguna aparición real**. Todas las
coincidencias son subcadenas de palabras inglesas — «deter**nist**ic», «mecha**nist**ic» — lo que vale
también como aviso de que un grep ingenuo de «nist» da falsos positivos en este proyecto.

## Qué haría con esto

- **Para el segundo final, C está por delante de B en todo lo medible en limpio**, y la pareja A+C
  cubre más moléculas que A+B′ (380 frente a 366, según Codex).
- **Pero C mueve 109 cabezas frente a las 19 de B.** Con el público a 0,532 y el bronce en 0,532, una
  variante que cambia 109 primeros puestos tiene más varianza hacia arriba y hacia abajo. Si el
  objetivo es asegurar la medalla, B es la apuesta conservadora; si es maximizar, C.
- **Lo que falta y es barato:** medir C contra **B′** en nuestro panel, por paneles, porque toda la
  advertencia de Codex está en esa comparación y aquí no la tengo.

## Reproducir

```
exp102/variante_c.py     # tabla, IC bootstrap, cabezas y control de fuga
exp102/variante_c.log
```
