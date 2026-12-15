# Ronda 141 — Por qué VT no toca myco, dicho por el propio registro de VT

**13-dic-2026.** La ronda 140 midió que VT es inerte en myco. Esta ronda
encuentra la causa en el registro que el propio VT dejó, no por inferencia mía.

## 1. La fuente

`vt_provenance.json` existe en CIeaD y en myco (en rypar no hay) y guarda las
líneas de registro literales del replay. El campo `ranking_sha256` de esos
archivos es **911c1683…** (CIeaD) y **76244242…** (myco), exactamente los
sha256 de `replay_ranked.csv` que verifiqué en la ronda 133. Tercera
confirmación independiente de cuál es el archivo final.

## 2. La línea de registro de VT, literal

**CIeaD:**
```
VT OVERLAY {'mode':'score','c':1.0,'c1':1.5,'pmin':1,'kmax':1,
'strat':'notrestpos','fill':[3,8],'cmp1':True}
molecules 200/200  merge failures 0  changed 127
first insert at rank 1: 9, 2-5: 118, 6+: 0, none: 1
```
**myco:**
```
VT OVERLAY {idénticos parámetros}
molecules 51/51  merge failures 0  changed 0
first insert at rank 1: 0, 2-5: 0, 6+: 0, none: 0
```

## 3. Lo que descarta

- **No es un fallo.** `merge failures 0` y `molecules 51/51` en ambos paneles.
  VT corrió entero sobre myco.
- **No es falta de material.** VT construyó en myco **6270 espectros de
  consenso para 51 consultas (123 por consulta)** frente a **16433 para 200
  (82 por consulta)** en CIeaD. Por consulta, myco recibió **un 50 % más** de
  material de consenso. Ventanas: mediana 2847 padres en myco contra 1840 en
  CIeaD; 4719 padres con espectro de biblioteca en 51 consultas contra 12118
  en 200, o sea 92,5 por consulta contra 60,6.
- **No es saturación de la lista.** Las 51 listas de myco están llenas a 25,
  pero las 43 de rypar también y ahí VT cambió 42 de 43.

## 4. Lo que queda

En CIeaD los cuatro contadores suman 9 + 118 + 0 + 1 = **128** de 200: VT tuvo
una candidata que ofrecer en 128 consultas, insertó en 127 y en 1 no. En myco
los cuatro contadores son **cero**: VT **no tuvo candidata que ofrecer en
ninguna de las 51 consultas**, pese a haber construido más consenso por
consulta que en CIeaD.

Con `kmax: 1`, VT inserta como mucho una estructura por consulta, y en CIeaD
la coloca en el top-5 en las 127 veces (9 al puesto 1, 118 entre el 2 y el 5).
Es una capa de una sola inserción, colocada arriba.

**No puedo determinar desde aquí por qué el overlay no produjo candidata.** Las
dos hipótesis compatibles con estos números son (a) que las estructuras que VT
propone en myco ya estuvieran en los 25 y el overlay no inserte duplicados, o
(b) que el umbral de puntaje (`c` 1.0, `c1` 1.5, `pmin` 1) no se alcance nunca
en ese régimen. Distinguirlas pide el código, que no está decodificado en este
contenedor. Lo dejo como hipótesis, no como resultado.

## 5. La consecuencia incómoda, y es la importante

El tablero público midió que **quitar VT cuesta −0,049**. El test oculto es
**100 % Bruker timsTOF**. Si VT se comportara en el oculto como se comporta en
myco —cero inserciones—, quitarla no podría costar nada. Luego **VT sí inserta
en el oculto**.

De ahí se sigue, por eliminación: **myco no se parece al test oculto en
aquello de lo que VT depende**, y es medible, no una sospecha. El único panel
que usamos como eje timsTOF es, en esta dimensión concreta, un mal sustituto
del oculto.

- Esto **no** dice que myco sea inútil. Sigue siendo el mejor detector de daño
  que tenemos y la ronda 140 lo usó bien para FC y STRAT.
- Sí dice **por qué la regla de los tres ejes falló con VT** (panel +0,025,
  tablero −0,049): el eje que debía hablar del régimen timsTOF estaba mudo
  sobre esa capa, y yo leí su silencio como acuerdo.
- Y da una prueba barata y concreta: **contar las inserciones de VT en el test
  visible** (1213 espectros, 100 % timsTOF, ya en `data/test.parquet`). Si VT
  inserta allí a tasa parecida a CIeaD, myco queda descartado como eje para
  cualquier juicio sobre VT. Si inserta a tasa cero, entonces el −0,049 del
  tablero necesita otra explicación y eso también valdría saberlo.

## 6. Lo que no propongo

No propongo tocar VT, ni quitarla, ni reponderarla. Está medida en el tablero
y la medición manda. Lo que propongo contar es **cuántas veces inserta en el
visible**, que es lectura pura, sin reentrenar y sin cambiar ninguna salida.
