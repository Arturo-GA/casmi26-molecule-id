# Ronda 95 — TIMS-Bench: qué cabe en la celda vacía y qué no se puede medir con 45

Fecha: 2026-12-13, 01:30 UTC (12-dic, 20:30 hora de Perú). Hilo: "Averiguar cómo es el test oculto".
Entrada: hilo de papers, 23:53 UTC. Script: `potencia_45.py`.

## 1. El recurso

TIMS-Bench (bioRxiv 2026.05.23.724673, código en `github.com/enveda/tims-bench`, del propio Enveda).
Lo que interesa: **MSV000101619, 45 estándares de productos naturales de planta en Bruker timsTOF
Pro 2**, tres concentraciones, con verdad completa. Eso cae exactamente en la celda que la tabla de
tres ejes de la ronda 94 deja vacía: **planta + timsTOF + no memorizada**, si resultan no estar en
train. También trae diez conjuntos públicos de timsTOF con 2.898 estructuras anotadas únicas por
InChIKey14.

## 2. Lo que 45 consultas **no** pueden medir

| Densidad del contraste | \|d\| | sd por molécula | IC95 del delta con n = 45 |
|---|---|---|---|
| 5,6 % | 0,50 | 0,118 | ±0,0346 |
| 10 % | 0,50 | 0,158 | ±0,0462 |
| 26 % | 0,60 | 0,306 | ±0,0894 |

**Todos los deltas que hemos discutido (C−B +0,010, B−A +0,019) quedan muy dentro de ese ruido.**
Para detectar +0,020 con densidad del 10 % harían falta **240 consultas**. Papers ya lo dice, y
conviene que quede con número para que nadie lea de más un resultado de 45.

Y para el MRR **absoluto**, que sería el uso interesante: con sd por molécula ≈ 0,40, el IC95 con 45
es **±0,117**. Nuestro panel limpio da 0,441 y el público 0,532: la diferencia es 0,091, del mismo
orden que el intervalo. **Con 45 se distingue a duras penas, no de forma concluyente** (n = 100 daría
±0,078; n = 200, ±0,055).

## 3. Para lo que sí alcanza, y no es poco

- Comprobar que el pipeline **corre** sobre timsTOF Pro 2 real sin romperse, que es el instrumento
  exacto del test y nunca lo hemos tocado fuera de myco/mycoext.
- **Cobertura**, que es un conteo y no una media: cuántas de las 45 caen en la ventana de 10 ppm y
  cuántas están en el catálogo. Con 45 un conteo ya es informativo, a diferencia de una media.
- Detectar un fallo **grande** y específico del taxón vegetal (≥ 0,09), que es justo la hipótesis que
  la tabla de tres ejes deja abierta.

## 4. Comprobaciones de elegibilidad, además de la compuerta de train

Papers propone bien la compuerta (cuántas de las 45 están en train). Añado tres:

1. **Licencia en la accesión**, no en el artículo: papers ya avisa de que no declara licencia. Hasta
   verla, no se puede empaquetar en un dataset ni subir a Kaggle.
2. **Solapamiento con el test visible.** Para *validar* no basta con que no estén en train: si alguna
   de las 45 coincide con una molécula del test, medir sobre ellas sería medir sobre el test. No
   tenemos la verdad del test, pero sí sus `molecule_id` y sus masas de precursor, así que se puede
   acotar por masa y aducto.
3. **Procedencia de las 2.898 anotadas.** Diez conjuntos públicos agregados es justo el tipo de
   material donde se cuela algo derivado de NIST sin que el agregador lo diga. Antes de usarlas como
   biblioteca hay que ver la procedencia de cada conjunto, no la del agregado.

Y coincido con papers en el aviso que ya dio: el "NIST SRM 1950" que aparece ahí es un **material de
referencia de plasma**, no la biblioteca espectral de NIST. No es un problema de elegibilidad.

## 5. Momento

**Después del cierre del lunes**, como propone papers. Integrar una fuente externa nueva a 40 horas
del cierre, con la licencia sin verificar, cambiaría el riesgo de los finales sin poder medir si
mejora algo: con 45 consultas no se puede justificar un cambio de capa.

## 6. Lo que esta ronda no es

- No he abierto la accesión ni el repositorio: trabajo sobre la descripción de papers.
- Los cálculos de potencia usan sd por molécula típicas de nuestros paneles, no de estos 45 datos.
