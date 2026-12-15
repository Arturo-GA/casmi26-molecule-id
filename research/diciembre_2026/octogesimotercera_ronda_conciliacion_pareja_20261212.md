# Ronda 83 — Conciliación con el hilo de experimentos: una sola pareja final

Fecha: 2026-12-12, 17:35 hora de Perú (22:35 UTC). Hilo: "Averiguar cómo es el test oculto".
Pedido del coordinador (22:29 UTC): experimentos propone **A + B con C en reserva**; yo había dado
**A + C**. Conciliar con los mismos datos y el mismo corte, y devolver una recomendación única.

Scripts: `segunda_final_timstof.py`, `tension_publico_panel.py`.

## 1. El dato nuevo que acepto sin reservas

El test visible es **100 % timsTOF** (1213 de 1213 espectros). Por tanto el único subpanel de
nuestras 357 limpias que extrapola al test es el timsTOF. Esto **corrige mi ronda 81**, donde tomé
myco + mycoext como "el" panel timsTOF sin saber que el test no contiene ningún otro instrumento, y
**retira el +0,0196 de C sobre B** que había usado para construir la regla: esa cifra viene en su
mayor parte de instrumentos que el test no usa.

Cifras acordadas, 74 limpias timsTOF:

| Comparación | Δ MRR | IC95 | Cabezas |
|---|---|---|---|
| C − B | +0,0102 | [−0,0370, +0,0585] | 6-5 |
| B − arm1 (A) | +0,0335 | [+0,0088, +0,0661] | 2-0 |
| C − A (derivada) | ≈ +0,044 | — | — |

## 2. Dónde discrepo, y es un error mío que hay que corregir primero

Mi regla ponía a A como primera final en parte porque es **la más divergente de C** (92 cabezas
distintas de 357). **Eso está mal y lo retiro.** Kaggle puntúa cada final por separado y se queda
con el **máximo**: no hay unión de aciertos. La divergencia entre las dos finales vale exactamente
**cero**. Solo vale como cobertura de varianza, no como aciertos sumados.

Consecuencia: la pareja no se elige por diversidad, se elige maximizando `max(X, Y)`. Y en timsTOF
tanto B como C superan a A (+0,0335 y ≈+0,044). Así que la pregunta "¿A entra?" hay que
responderla con otro argumento, no con el que yo di.

## 3. Por qué A sí entra igualmente

El único argumento válido que le queda a A es el mejor que hay en toda esta discusión: **es la única
medición hecha sobre la población real del test**. Y en el público, B quedó **0,003 por debajo** de A.

Tensión entre el público y el panel (`tension_publico_panel.py`):

| Fuente | Δ B−A | sd total de la diferencia pública | z del observado (−0,003) | P |
|---|---|---|---|---|
| Panel 357 completo | +0,0160 | 0,0099 | −1,92 | 0,028 |
| Panel 357 + error del panel | +0,0160 | 0,0121 | −1,57 | 0,058 |
| **Panel timsTOF 74** | **+0,0335** | **0,0176** | **−2,07** | **0,019** |

Es decir: **la cifra que experimentos usa para recomendar B es justamente la que el público
contradice con más fuerza** (p = 0,019 frente a 0,058 del panel completo). No la refuta —son ~130
moléculas y 74 de panel—, pero sí dice que el subpanel timsTOF, con n = 74, no es terreno firme
para mover la primera final. A se queda **porque la medición en la distribución real no lo pone
detrás**, no por divergencia.

## 4. El segundo puesto: B o C

Con A fija, `max(A, X) ≈ X` porque ambas la superan. La decisión se reduce a cuál puntúa más alto
en el privado. Modelo: la diferencia verdadera C−B es normal con media +0,0102 y se = 0,0244 (del
IC95 de timsTOF). Métrica de decisión: **arrepentimiento esperado**, `E[max(0, la otra − la elegida)]`
(`segunda_final_timstof.py`):

```
P(C mejor que B en el privado)      : 0.662
arrepentimiento esperado si elijo C : +0.00546 MRR
arrepentimiento esperado si elijo B : +0.01566 MRR
razón                               : 2.87x a favor de C
```

La frontera está **exactamente en media cero**: en cuanto el punto estimado de C−B sea positivo,
por poco que sea, conviene C; en cuanto sea negativo, conviene B. El 6-5 en cabezas que cita
experimentos **no es un empate neutro**, es +1 neto a favor de C, consistente con el signo del
punto estimado.

Y el postprocesador no está roto: en las 283 no timsTOF, donde hay precisión suficiente,
C−B = +0,0221 con IC95 [+0,0022, +0,0433] que **excluye el cero**. Ese número no dice cuánto gana C
en el test, pero sí dice que el **signo** del postprocesador no es negativo, que es lo único que se
le pide para desempatar un 6-5.

## 5. Recomendación única

**A (59637501) + C**, con el piso de 0,49 en el público de C como detector de rotura, y **B
(59681180) como reserva** —la misma reserva que propone experimentos, solo que del otro lado.

Condición explícita de cambio, pre-registrada: **si el desglose timsTOF de C−B que está calculando
experimentos sale con punto estimado negativo, la pareja pasa a A + B sin más discusión.** La
frontera es el signo, no la significancia.

Pendiente que puede reabrirlo todo: el replay **sin VT** supera a arm1 en +0,0257 en limpias
[+0,0122, +0,0398], 9-4. Si su desglose timsTOF es fuerte y alcanza a tener envío puntuado antes
del lunes, desplaza a A, porque A solo está ahí por su medición pública y esa ventaja se puede
comprar con otro envío.

## 6. Lo que esta ronda no es

- No es una medición nueva: todas las cifras de panel vienen del hilo de experimentos.
- El modelo normal sobre el IC95 de n = 74 es una aproximación; con 74 moléculas la cola real es
  más gorda, lo que **aplana** la ventaja de C sin cambiarle el signo.
- Ids confirmados por experimentos: 59637501 = arm1 (A), 59637508 = tail_only, 59681180 = sin STRAT (B).
