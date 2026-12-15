# Ronda 43 — Bancos de estructuras (cerrado) y generación de novo (abierto con reserva)
2026-12-12 · hilo de investigación

## 1. Bancos públicos de productos naturales: CERRADO con números

La clase 3 se define como ausente de PubChem **y** de COCONUT. Un banco nuevo sólo sirve
si aporta estructuras que **no estén en PubChem**, contadas por InChIKey14.

Dato: NPASS 3.0 (actualización 2026, *Nucleic Acids Research* 54:D1519) declara **204.023
NP únicos**, frente a **695.119 de COCONUT** en su propia tabla comparativa — es **3,4
veces más pequeño** que lo que ya tenemos. Su propio artículo no declara ninguna
estructura fuera de PubChem. NPAtlas, SuperNatural, KNApSAcK y CMAUP depositan
sistemáticamente en PubChem, así que por construcción no aportan clase 3.

Evidencia interna concordante (hilo de experimentos): LOTUS, PubChemLite, ChEBI y LMSD ya
están cubiertos por los assets v4g; HSQC-Atlas aportó 5.450 estructuras fuera del pool y
no mejoró nada (+0,00015 en la cola, −0,0035 en el puesto 3).

**Conclusión: la vía de bancos públicos de estructuras está cerrada.** No la reabro sin
un banco que declare un número grande de InChIKey14 ausentes de PubChem, y ninguno lo
declara. Los hosts de descarga (coconut.naturalproducts.net, npatlas.org, bidd.group)
están además bloqueados por la política de red de esta sesión, así que ni se podría medir
desde aquí.

## 2. Generación de novo: la aritmética también la cierra como reemplazo

Si la clase 3 no está en ningún banco, el único camino es **construir** la estructura.
Fuentes medidas:

- **DiffMS** (coleygroup/DiffMS, difusión condicionada al espectro), en MassSpecGym:
  **2,30 % top-1 exacto, 4,25 % top-10**.
- **FOAM** (arXiv 2602.07709, Formula-constrained Optimization for Annotating
  Metabolites, coleygroup/foam): no es un generador entrenado, es una **búsqueda** —
  algoritmo genético sobre grafos restringido a la fórmula, puntuado con ICEBERG.
  MassSpecGym con semillas DiffMS+PubChem, una generación: **1,50 % top-1, 10,28 %
  top-10**.

Nuestro 0.532 de MRR implica un top-1 del orden del 45-50 %. Un generador al 1,5-2,3 % de
top-1 está **dos órdenes de magnitud por debajo** y no puede reemplazar la recuperación.
Como relleno de cola el valor esperado también es despreciable: con ~120 consultas de
clase 3 de las 400 y un 4,25 % de top-10, salen ~5 moléculas en puestos 5-10, es decir
**≈ +0,002 de MRR**, por debajo del ruido de 0,014 de un solo puntaje público. Más GPU y
dependencias que no instalan en cp313.

Nota de licencia y reglas: FOAM en NIST'20 usa ICEBERG entrenado en NIST, **prohibido**
para nosotros. Su variante MassSpecGym reentrena ICEBERG en MassSpecGym y es limpia. Los
pesos están en Zenodo (10.5281/zenodo.18502041), host bloqueado en esta sesión.

## 3. El dato que sí abre algo: generar recupera, puntuar no

El número interesante de FOAM no es el top-1. Es que en NIST'20, con semillas de PubChem
y tres generaciones, **la estructura verdadera aparece en algún momento de la búsqueda en
el 68,1 % de los casos**. Es decir: el generador **sí** alcanza la respuesta; el cuello de
botella es **ordenarla**, no construirla. Coincide exactamente con el mensaje de MS-AGG de
la ronda 42: el agregador es la palanca, no la herramienta individual.

Hipótesis: **un generador restringido por fórmula, ordenado por NUESTRA fusión en lugar de
por ICEBERG solo.** Nuestro ordenador es el componente más fuerte que tenemos; el
generador de FOAM (AG sobre grafos) es estrictamente más expresivo que nuestro
`matching_transforms` de ≤ 2 pasos.

Reservas explícitas, y son grandes:
1. El 68,1 % es sobre NIST'20 — moléculas tipo fármaco, no productos naturales, que son
   más grandes y más decorados. No hay garantía de transferencia.
2. FOAM está **restringido por fórmula** y nosotros no tenemos fórmula de oro. R35 midió
   MRR 0.536718 con fórmula oráculo frente a 0.337024 real: la fórmula está lejos de
   resuelta. Sin fórmula, el espacio del AG explota.
3. Recall de generación ≠ calidad de orden. El 68,1 % es "aparece alguna vez", no "queda
   entre los 25".
4. Quedan dos días para el cierre del 14-dic. Un AG sobre grafos para 400 consultas **no
   es construible en dos días**. No lo propongo para esta competencia.

## 4. Lo único accionable de esta ronda, y es barato

Nuestro stack **ya genera**: `gen_n_analog 6`, `gen_max_total 150`, `matching_transforms`
≤ 2 pasos, y el runner de P5 **ya guarda** por molécula la lista `gen` de productos
generados con su padre (`p5tail_runner.py`, campo `molecules_data[mid]['gen']`).

**G43 — censo de la generación propia (minutos, sólo lectura de artefactos existentes).**
Sobre el panel con verdad conocida (Rypar 43 + CIeaD 200 + Myco 51, descontando lo
contaminado): de las consultas donde la verdad **no** está en el pool recuperado, ¿en
cuántas aparece entre los candidatos **generados**? Y si aparece, ¿en qué puesto queda?

- Si la respuesta es **0 en todas**, la generación queda cerrada empíricamente para
  nosotros y lo documentamos como descarte con dato, no como opinión.
- Si aparece pero en puestos malos, el arreglo es **reordenar**, no generar — barato y
  dentro del presupuesto de dos días.

Es el único experimento de esta ronda que cabe antes del cierre y no consume GPU, ni cupo,
ni envío.
