# Estrategia para superar al top 2 (escrita el 18-sep-2026)

> Revisión del 4-oct-2026: el top público pasó de 0.353 a 0.471 y los notebooks públicos
> llegan a 0.405. Qué se mantiene de este plan y qué cambia está en
> [ARCHITECTURES.md](ARCHITECTURES.md) §5. El plan de abajo no se ha modificado.

Estado: nuestro exp_000 = **0.230** (canales 1–2, sin ranker). Top público: m3r1al
**0.353**, Ozymandias31415 **0.348**; ninguno tiene notebook público. Todo el pelotón
0.33–0.35 desciende del mismo linaje público (prvsiyan → haideptry → beraterolelk):
cuatro canales + GBDT calibrado. Nadie ha publicado nada distinto.

## 1. Dónde está el puntaje (y dónde no)

El LB se descompone por clase de novedad del test:

```
LB ≈ A · MRR₁ + B · MRR₂ + C · MRR₃
```

| | Clase 1 (con espectro público) | Clase 2 (en PubChem/COCONUT, sin espectro) | Clase 3 (nueva) |
|---|---|---|---|
| valor por unidad de MRR | A ≈ 0.162 | B ≈ 0.22–0.27 (ya descuenta el recall del pool, ρ≈0.6) | C ≈ 0.35–0.45 |
| MRR del linaje público | ≈ 0.92 | ≈ 0.75–0.79 (local, optimista) | **0** |
| techo con ranking perfecto | 0.162 | 0.25 | 0 |

Consecuencias:

1. **El paradigma actual tiene techo ≈ 0.41–0.43** y el top ya está en 0.353. Lo que
   queda por ranking es ≤ 0.06 y cada décima cuesta más que la anterior.
2. **Lo que vale cero para todos** es enorme: la Clase 3 completa y el ~40 % de la
   Clase 2 cuyo compuesto está en PubChem pero no en COCONUT ∪ train. Entre ambas,
   más de la mitad del test no es alcanzable por nadie hoy.
3. Por tanto, para *superar* (no empatar) al top hay que mover **el recall**, no solo
   el orden. Ese es el único terreno donde no compiten 300 forks del mismo notebook.

El ruido del LB es ±0.006 por semilla del ranker (medido por ellos enviando el mismo
notebook dos veces). Cualquier mejora menor que eso no se puede ver en el LB: la
validación local es el instrumento, y el LB solo confirma.

## 2. Plan en tres capas

### Capa 0 — Paridad (necesaria, no suficiente): 0.23 → ~0.29

Todo medido por otros; solo hay que implementarlo bien.

- Un espectro representativo por estructura para la búsqueda de análogos (0.52 vs
  0.49 con varios) y ~10× más rápido que nuestro v1.
- Consulta por espectro, agregación por estructura (no fusionar).
- **Sin recorte de candidatos**: un cap de 80 borra el 25 % de las respuestas de
  Clase 2 y es invisible en validación.
- Fragmentación in-silico (romper 1–2 enlaces, fracción de intensidad explicada):
  ortogonal a la propagación (correlación 0.058), 0.521 → 0.545.
- Ranker GBDT calibrado sobre simulaciones propias de Clase 1 y 2; W1 barrido (su
  óptimo 0.45, se mueve cuando cambia un canal); profundidad 10; 3 priors × 3
  semillas.
- Validación local con las dos fugas evitadas: (a) ningún feature que revele si la
  estructura viene de train o de COCONUT; (b) en la simulación de Clase 1 se quita la
  *librería de origen* de la consulta, no solo su InChIKey.

### Capa 1 — Nuestros canales en CPU (donde ellos ponen una GPU): ~0.29 → ~0.32

- **Huella de consenso**: promedio ponderado (sim³) de las huellas de los análogos;
  cada candidato se puntúa contra ese perfil. Es una predicción no paramétrica de la
  huella desde el espectro: hace en CPU parte de lo que hace su transformer.
- **Canal de fórmula**: descomposición de cada fragmento en subfórmulas CHNOPS de la
  fórmula del candidato (estilo SIRIUS/MIST-CF). Separa candidatos de la misma masa
  nominal con fórmula distinta, cosa que ni la propagación ni la fragmentación por
  enlaces hacen bien. Barato y sin entrenamiento.
- **Pérdidas neutras**: comparar `precursor − m/z`. Las pérdidas son invariantes a la
  masa, así que los análogos alinean sin desplazamiento; evidencia distinta a la de
  los fragmentos.
- **Peso por instrumento y aducto**: el test es 100 % timsTOF; los análogos medidos
  en timsTOF (enveda-180, np-examples) y con el mismo aducto son más fiables. Hoy
  todos pesan igual.

### Capa 2 — Recall dirigido (la apuesta asimétrica): +0.02 a +0.05

El propio autor del linaje deja escrito el problema abierto: *el 57 % de las
verdaderas están a una o dos transformaciones biosintéticas (+CH₂, +O, +hexosa…) de
su mejor análogo*. Y midió que añadir PubChem entero (o incluso sus 10 mejores
isómeros) es catastrófico por dilución. Nadie ha cerrado ese hueco.

Propuesta: **generación dirigida de derivados**. Para cada molécula, aplicar a sus
mejores análogos un conjunto pequeño de transformaciones enzimáticas frecuentes en
productos naturales (metilación O/N, hidroxilación, glicosilación con hexosa/pentosa/
ramnosa, acetilación, malonilación, prenilación, ±H₂O, ±2H) y conservar solo los
derivados cuya masa exacta cae en la ventana de ±10 ppm de la consulta y que no
están ya en el pool. Puntos clave que lo distinguen de "añadir PubChem":

- Entran **decenas**, no miles, y solo cuando la evidencia de análogo es fuerte.
- El ranker se entrena con una **simulación de Clase 3** (quitar la estructura del
  pool y de la librería, y ver si sus derivados generados la recuperan), de modo que
  aprende *cuándo* un derivado generado es plausible en vez de descartarlo siempre.
- Los isómeros posicionales del mismo derivado se separan con fragmentación
  in-silico y canal de fórmula, no con Tanimoto (que los ve idénticos).

Si funciona, es lo único del plan que suma puntos donde **todos** los demás tienen
cero: parte de la Clase 3 y la Clase 2 fuera de COCONUT.

### El canal 4 (espectro → huella): la decisión pendiente

Es el canal que lleva al linaje público de ~0.27 a ~0.30 y necesita GPU para
*entrenarse* (la inferencia es CPU). Tres opciones:

| opción | costo | valor esperado | observación |
|---|---|---|---|
| a) entrenar el nuestro en un notebook GPU aparte y adjuntar los pesos | ~10 h GPU (Kaggle da 30 h/semana gratis) | +0.02–0.03 | el envío sigue siendo CPU; modelo propio |
| b) usar el modelo público de prvsiyan (`casmi26-fp-models-v2`) | 0 | +0.02–0.03 | permitido por las reglas, pero es su modelo |
| c) no usarlo; solo huella de consenso + canales CPU | 0 | +0.01 | probablemente insuficiente para pasar 0.35 |

## 3. Expectativa honesta

| hito | LB esperado |
|---|---|
| Capa 0 | 0.28–0.30 |
| + Capa 1 | 0.30–0.33 |
| + canal 4 (a o b) | 0.33–0.36 |
| + Capa 2 si funciona | 0.35–0.40 |

Superar 0.353 es plausible con Capa 0 + 1 + canal 4 y **al menos una** de las
palancas de recall funcionando. Sin canal 4, el techo realista queda en ~0.33. El
top también mejorará en los tres meses que quedan; la ventaja sostenible es la
Capa 2, porque es la única que no está en el notebook que todos copian.

## 4. Orden de ejecución y criterio de avance

1. Validación local (simulación C1 + C2, 250 consultas por clase) — sin esto nada de
   lo demás se puede medir. Objetivo: reproducir sus cifras (MRR₁ ≈ 0.9, MRR₂ ≈ 0.5
   solo con propagación).
2. Capa 0 completa → un envío. Debe superar 0.27 o algo está mal.
3. Capa 1 canal por canal, cada uno con su medición de ΔMRR₂ en validación; entra
   solo si supera el ruido (0.006) → un envío.
4. Canal 4 según decisión.
5. Capa 2 con simulación de Clase 3; primero medir *retención* (¿el derivado correcto
   entra en la lista?) y luego MRR.

Regla: un envío por capa, nunca por ajuste de constante. El LB da 5 al día pero cada
uno es una re-ejecución de una hora y su ruido es ±0.006.
