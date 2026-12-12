# Puestos muertos por masa en las listas finales: no existen

**12-dic-2026 · medición en CPU, 0 envíos, 0 GPU · `exp102/w1.py`, salida en `exp102/w1.log`**

## La pregunta

La métrica solo premia la verdad, y la masa neutra de la verdad coincide con el precursor por
construcción (error del timsTOF, unos pocos ppm). Entonces una candidata cuya masa exacta cae lejos de
esa ventana es un puesto que casi nunca puede pagar: peso muerto, pero **en un puesto bueno**, no en el
23 al 25. Cambiar uno de esos por una candidata dentro de ventana valdría del orden de 1/puesto en vez
del 1/24 que puede dar una inserción en la cola, o sea un multiplicador de dos cifras sobre la mejor
idea medida hoy. Por eso valía la pena mirarlo antes que cualquier otra cosa.

## El resultado

Medido sobre las 607 moléculas de la réplica del panel (`exp100/out/w_base/submission.csv`), con la masa
neutra de cada consulta tomada de `effective_query_spectra.parquet` y la masa exacta de cada candidata
calculada con RDKit:

| Umbral | Puestos fuera de ventana | Listas con al menos uno |
|---|---|---|
| ±10 ppm | **0 de 15.175** | 0 de 607 |
| ±25 ppm | 0 de 15.175 | 0 de 607 |
| ±50 ppm | 0 de 15.175 | 0 de 607 |

**No hay ni un solo puesto fuera de ventana en ninguna de las 607 listas.** Probé también ±25 y ±50 ppm
por si algún canal metía errores de aducto o de isótopo, y tampoco.

Y el control de seguridad que habría hecho falta si hubiera habido huecos: de las **522 de 607** listas
que contienen la verdad, la verdad cae fuera de ventana en **0** casos, a cualquiera de los tres
umbrales.

## Lo que implica

1. **No hay hueco donde insertar.** La premisa de la idea era que parte de los puestos 7 a 25 fuese
   relleno de otros canales ajeno a la ventana de masa. No lo es: todos los canales respetan la ventana,
   así que los 25 puestos de cada lista son candidatas legítimas por masa. Insertar algo nuevo obliga a
   **sacar** una candidata válida, y eso ya no es ganancia gratis sino un intercambio con riesgo.
2. Esto explica por qué MASS-TOP8 daba tan poco (+0,0002): no estaba corrigiendo basura fuera de banda,
   solo reordenando dentro de una ventana ya limpia.
3. Las 58 listas de ventana corta (10 candidatas o menos del pool a ±10 ppm) no son un caso aparte: al
   no haber puestos muertos en ninguna lista, tampoco los hay en esas.

## Reproducir

```powershell
cd C:\Users\MSI\Documents\KAGGLE\CASMI\exp102
& 'C:\Users\MSI\Documents\Codex\Proyectos\casmi26-molecule-id\.venv\Scripts\python.exe' -B -I -W ignore w1.py
```
