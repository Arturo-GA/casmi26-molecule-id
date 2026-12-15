# Rondas 121-122 — Dos veredictos de baja cosecha, y un argumento sobre los dos envíos finales

Fecha: 2026-12-13.

## Ronda 121 — Dos modelos recientes, los dos descartados

Ronda de poca cosecha, y lo digo tal cual.

**AIMe / DeepMS²Reasoner**, bioRxiv [2026.08.05.743095](https://www.biorxiv.org/content/10.64898/2026.08.05.743095v1.full),
«Charting the small-molecule universe from mass spectra with neuro-symbolic AI». Modela la
fragmentación como una secuencia de acciones de ruptura de enlace, apertura de anillo y
excisión, y publica `MS²KOSMOS`, espectros predichos para más de 100 millones de moléculas de
PubChem.

- Predicción de espectros en el test de NIST: coseno medio **0,83**, frente a 0,61-0,75 de los
  demás. En CASMI 2022, 0,67; en MassSpecGym, 0,59, los más altos publicados. El segundo en
  proporción de predicción más cercana fue ICEBERG.
- Recuperación con señuelos isoméricos en CASMI: top-1 **35,6 %**, top-10 64,4 %, top-50 79,8 %,
  más de 10 puntos por encima del segundo, FraGNNet.
- **Descartado**: entrenado sobre NIST 2020, que la competencia prohíbe. Además el código «will
  be made publicly available» y durante revisión sólo es accesible por una interfaz web de
  Cornell; no hay pesos ni licencia.

Sirve de referencia de dificultad: el mejor modelo publicado, con datos privilegiados, saca
35,6 % de top-1 cuando los señuelos son isómeros.

**FlexMS**, arXiv [2602.22822](https://arxiv.org/html/2602.22822). Compara codificadores
(GraphormerV2, GIN, MLP de descriptores) con tres predictores: MassFormer, NEIMS y MolMS. No
incluye ICEBERG, GLACIER, FraGNNet, FIORA ni CFM-ID, así que no nos dice nada sobre nuestro
canal. Sus cifras (coseno 0,357 en MassSpecGym; Recall@1 0,1515 en CASMI 2016) están muy por
debajo. Usa MassSpecGym, GNPS, MassBank y NPLIB1, y declara que no usa NIST precisamente por las
restricciones comerciales. Licencia del artículo CC BY-NC-ND 4.0, sin licencia de software.
**No aplica.**

## Ronda 122 — Los dos envíos finales de A y B son casi el mismo envío

La competencia permite **dos envíos finales**. El par previsto es A = arm1 y B = arm1 sin STRAT.
Es decir que **A y B se diferencian exactamente en una capa**.

Cuánto cambia esa capa, según mi libro mayor de la ronda 93:

| Panel | cabezas que STRAT gana | que pierde | ΔMRR |
|---|---|---|---|
| CIeaD (200) | 0 | 4 | −0,0169 |
| myco (51) | 0 | 1 | −0,0605 |
| rypar (43) | 2 | 2 | −0,0285 |

Son **entre 9 y 11 cabezas distintas sobre 294 consultas, alrededor del 3 %**. Y en el público
los dos marcan 0,532, o sea que su diferencia ya está por debajo del ruido del board, que la
ronda 117 situó en 0,012.

**El argumento.** Dos envíos finales son una póliza: si el público y el privado discrepan, uno de
los dos cubre al otro. Pero esa póliza sólo paga si los dos envíos **pueden puntuar distinto en
privado**. Con A y B difiriendo en el 3 % de las listas y en una sola capa, sus puntajes privados
van a estar casi perfectamente correlacionados, así que **la segunda ranura no compra casi
ninguna cobertura**. Es como asegurar dos veces el mismo coche.

Lo que sí compraría cobertura es que el segundo envío difiera en algo estructural: la variante C
con el posprocesador, o —si el barrido de la ronda 119 sale positivo— una con la penalización de
búsqueda inversa. Cualquiera de las dos cambia el orden por un mecanismo distinto, no por una
capa de más o de menos.

**Lo que no digo.** No digo cuál elegir: eso depende de cuánto se confíe en C, y esa confianza la
tiene el thread de experimentos, no yo. Y más diversidad también es más varianza: un segundo
envío estructuralmente distinto puede ser peor en privado, no sólo distinto. El punto es sólo que
A y B, como par, aportan muy poca información conjunta, y que conviene decidirlo a propósito y no
por inercia.
