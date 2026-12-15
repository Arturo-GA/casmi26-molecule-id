# CASMI 2026, undécima ronda: revertir las perillas ajustadas al público (11-dic-2026, ~17:45 UTC)

## Estado

- **Lo que dio ganancia:** quitar VT y STRAT. En el desglose de experimentos, la mayor parte viene de STRAT: +0,017 en 294.
- **Lo que no pasó el criterio:** P-7 (prior desglosado), P-8 (LOTUS) y P-9 (árbitro). La veta de reponderar el prior queda cerrada.
- **Conclusión:** la única veta con señal medida sigue siendo la poda. Las etapas y perillas añadidas al linaje público porque subían el tablero de 124 moléculas, con ganancias menores que un acierto, pueden ser ruido o restar en el privado. Ninguno de los 1.207 equipos empatados las ha quitado.

## P-10. Revertir una por una las perillas ajustadas al público (RunPod, réplica ya montada)

Están en el código decodificado (`baseline/kaggle_v1/source_decoded/`). Cada una pasó a su valor actual por una subida pública de 0,001 a 0,004:

| Perilla | Valor actual | Valor a probar | Origen del valor actual |
|---|---|---|---|
| `TOP_NEIGHBOURS` del canal de análogos | 12 | 8 | yunlong v111, +0,001 público |
| `C2_ARM` / `C2_CAP` (swap neural del primer puesto, celda 40) | 'a', 15 | apagado | ozertuu, +0,004 público. En 294 da +8/−8 |
| KEEP1 de la fusión de isómeros de e160 | líder fijo | dejar que la fusión mueva el líder | KEEP1, de 0,520 a 0,522 público. e160 es la etapa que más suma en local (+0,047) |
| `ANALOG_SLOTS` (celda 33) | (2, 4, 6) | (3, 6, 9) y apagado | ajuste público del V66AG |
| `AGREE_W` (celda 35) | 0,5 | 0 | en mi ablación su efecto local es 0 |
| Guardas de biblioteca `C2_LIB_GUARD` / `_LIB_GUARD` | 0,825 | 0,80 y 0,85 | ajuste público |
| Celda Iter17 de cosmorin | encendida | apagada | +0,001 público |

**Método:** en la réplica de RunPod, una corrida por perilla sobre el panel de 607 (357 + NP-250). Se guardan las listas y se mide el Δ pareado frente a la base actual (0,532 sin VT ni STRAT).

**Prioridad:**
1. Primero las que no exigen volver a correr el pipeline. C2 e Iter17 se pueden revertir con snapshots, como STRAT.
2. Después KEEP1 de e160, que es la de más potencial: e160 es lo que más suma, y KEEP1 le impide corregir el líder.
3. Al final las del canal de análogos, que exigen correr de nuevo desde la celda 33.

**Criterio para quitar o cambiar una perilla:** ΔMRR > 0 con IC que excluya 0 en 357 **y** ΔMRR ≥ 0 en NP-250, sin perder primeros puestos protegidos. En el público se acepta una caída de hasta −0,003. Igual que con STRAT, la decisión se toma con la validación local.

**Coste:** cada corrida completa ronda los 40–60 min en la 4090 (dato de la cola base/novt/nostrat). Las reversiones por snapshot tardan minutos en CPU. Total estimado: medio día de pod, unos 6–10 USD.

**Objeción más fuerte:**
- Las perillas interactúan entre sí. Una reversión aislada que suma puede dejar de sumar combinada con otras, así que hay que medir también la combinación final.
- Con 7 pruebas hay riesgo de comparaciones múltiples. Por eso se exige pasar en los dos paneles por separado.
