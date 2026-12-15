# Ronda 49 — Cómo fabricar una B que difiera más de A sin ser peor

Fecha: 2026-12-12 (hora de Perú). Responde al encargo del coordinador.
Estado de partida (del hilo de experimentos): **A = 59637501 (0,532)**, **B = 59681180 sin STRAT
(0,529)**, con **19 primeros puestos distintos** y **+0,0155 sobre A en las 357 moléculas limpias**
del panel. Los cinco notebooks públicos candidatos son el mismo linaje, con el mismo primer puesto.

## 1. La operación que da divergencia de cabeza casi gratis

Si no hay otro linaje del que sacar una cabeza distinta, hay que fabricarla. Y hay **una sola
operación** que cambia el primer puesto **sin tocar ningún otro**: **intercambiar los puestos 1 y 2**.

Para una molécula intercambiada, el cambio de MRR es exactamente:

```
Δ = 0,5 · (p2 − p1)
```

donde `p1` y `p2` son la probabilidad de que la verdad estuviera en el puesto 1 y en el 2
**dentro del subconjunto que se intercambia**. Nada más se mueve: no se cae nadie del 25, no se
desplaza la cola.

**La clave:** el ranker puso 1 encima de 2, así que en general `p1 > p2`. Pero **en el subconjunto
donde el margen de puntuación entre el 1 y el 2 es casi nulo, `p1 ≈ p2`, y entonces el coste es
casi cero.** Ese subconjunto es divergencia gratis.

### Coste frente a lo que se compra

Coste (ΔMRR) de intercambiar una fracción de las cabezas, según la diferencia `p1 − p2` **en el
subconjunto elegido**:

| p1 − p2 | 5 % | 10 % | 20 % | 35 % | 50 % |
|---|---|---|---|---|---|
| 0,00 | 0,0000 | 0,0000 | 0,0000 | 0,0000 | 0,0000 |
| 0,02 | −0,0005 | −0,0010 | −0,0020 | −0,0035 | −0,0050 |
| 0,05 | −0,0013 | −0,0025 | −0,0050 | −0,0088 | −0,0125 |
| 0,10 | −0,0025 | −0,0050 | −0,0100 | −0,0175 | −0,0250 |
| 0,20 | −0,0050 | −0,0100 | −0,0200 | −0,0350 | −0,0500 |

Y lo que se compra, con la escala de la ronda 37 llevada a 357 moléculas: 5 % de cabezas distintas
≈ **+0,005**; 10 % ≈ **+0,008**; 20 % ≈ **+0,008**; 35 % ≈ **+0,011**; 50 % ≈ **+0,014**.

**Comparación directa:** la B de hoy tiene **19 de 357 = 5,3 %** de cabezas distintas. Intercambiando
el 20 % de menor margen, si en ese subconjunto `p1 − p2 ≤ 0,05`, el coste es **−0,005** y la
divergencia sube a 71 cabezas. Si `p1 − p2 ≤ 0,02`, el coste es **−0,002**. En los dos casos
**se compra más de lo que se paga**.

### El protocolo, y la única medición que hace falta

1. Sacar del ranker, para cada molécula, el **margen** entre la puntuación del puesto 1 y la del 2.
2. En las **357 limpias**, ordenar por margen y medir `p1` y `p2` **por deciles de margen**: cuántas
   veces la verdad está en el 1 y cuántas en el 2 dentro de cada decil.
3. Elegir el corte de margen donde `p1 − p2` deja de ser distinguible de cero, e intercambiar ahí.
   **Ese corte es el que maximiza divergencia por unidad de coste**, y sale de los datos, no de una
   corazonada.
4. Construir B con `herramientas/intercambiar_cabeza.py`, validar, y medir la divergencia real con
   `divergencia_envios.py`.

**Herramienta nueva, probada:** `herramientas/intercambiar_cabeza.py`

```powershell
.venv\Scripts\python.exe intercambiar_cabeza.py A.csv margenes.csv B.csv --frac 0.20
```

Acepta o bien una lista de `molecule_id`, o bien un CSV `molecule_id,margen` con `--frac`, en cuyo
caso intercambia la fracción de **menor** margen. Escribe un archivo nuevo, se niega a sobrescribir,
avisa de las filas con menos de dos candidatos y **informa la divergencia de cabeza conseguida**.

### Por qué esto es mejor que buscar otro linaje

- No depende de código ajeno ni de elegibilidad.
- El coste es **medible de antemano** sobre el panel limpio, no una apuesta.
- Y la divergencia es **sintonizable**: se elige el porcentaje.

**Aviso honesto:** intercambiar 1 y 2 produce divergencia **correlacionada con A** (el nuevo líder
sale de la misma lista y del mismo scorer). La simulación de la ronda 37 suponía divergencia
**independiente**, así que la ganancia real será **menor** que los +0,008 o +0,011 de la tabla. No sé
cuánto menor. Lo que sí es firme es el **coste**, que es aritmética exacta.

## 2. Qué conclusiones mías dependían del panel NP contaminado

Dato nuevo: **248 de las 250 moléculas del panel NP están en train.** Repaso de lo mío:

**No les afecta** (no dependen de pertenencia a train):
- La **ventana de masa** (E16, recall 1,0000 a 10 ppm): mide exactitud de masa del instrumento, no
  recuperación. Que el compuesto esté en train no cambia su error en ppm.
- Todo lo de la **clave de la métrica** (rondas 22-30, 46, 47): es RDKit, no datos.
- Las **simulaciones** de las rondas 19, 37, 40, 48 y esta: son modelos del privado, no usan panel.
- Los cierres por **leaderboard público** (bloque VT): son LB, no panel.
- El **perfil químico de HSQC-Atlas** (ronda 27): describe la química de una colección externa. Pero
  **la comparación contra `enveda-np-examples` sí queda tocada en su interpretación**: np-examples no
  sirve para medir rendimiento, solo para describir qué compuestos son. Yo la usé solo para lo
  segundo, así que la conclusión (clase 3 dominada por terpenoides) se mantiene, con su límite ya
  declarado de 60 filas de 8.815.

**Sí les afecta:**
- **Mi ronda 48 usó "3 verdades de 607"** para estimar r ≈ 0,49 %. Con el panel limpio hay que
  rehacerlo: si las 3 verdades están entre las 357, **r ≈ 0,84 %** y el primer puesto rentable sube
  del 9 al 6-7, aunque la ganancia sigue siendo de milésimas. **Si alguna de las 3 estaba en la
  parte contaminada, no cuenta y r baja.** Hay que recontar sobre las 357.
- **Cualquier número de MRR del panel NP anterior a hoy está inflado.** En mi inventario había
  registradas afirmaciones de terceros de ese tipo (NP MRR 0,568 frente a 0,386; np-examples 0,644
  frente a 0,330): **hay que tratarlas como no informativas**, igual que el +0,066 de Q-1 sobre la VT
  que ya resultó no trasladarse.
- Y una consecuencia general: **cualquier comparación que use `enveda-np-examples` como panel de
  validación está midiendo recuperación de biblioteca**, no identificación. Como `np-examples` es
  "la librería más cercana al test oculto", es justo el panel que más tentador resulta y el que más
  engaña.

## Lo que esto NO dice

- **No he medido ningún margen ni ningún p1/p2**: no tengo el ranker ni el panel aquí. El punto 2 del
  protocolo es imprescindible antes de elegir el porcentaje.
- La equivalencia "x % de cabezas distintas ↔ +0,00y" sale de la **simulación** de la ronda 37 con
  divergencia independiente, y aquí la divergencia **no** es independiente: es un techo, no una
  predicción.
- No sé si el ranker expone el margen directamente; si no, hay que sacarlo del propio scorer.
- No se tocó ningún archivo del repositorio ni ninguna submission.

## Scripts

`herramientas/intercambiar_cabeza.py` (probado) · `intercambio_cabeza_coste.py` (la tabla de costes)
