# Transporte hacia la distribución Enveda: elección de las 2 finales

Fecha: 2026-12-09. Código y salida completa en [transporte/](transporte/) (`transport_finales.py`, `tail_only_ranks.py`, `transport_finales.json`).

## Método

- **Consultas:** las 294 réplicas nativas de .531 (Rypar 43, CIeaD 200, Myco 51), con los rangos de `exp64/paired.csv`.
- **Rangos de Exp19 solo cola:** se reconstruyeron con el `promote(no_head=True)` embebido. Los rangos base coinciden 294/294 con paired.csv. Hay 3 rescates y 0 cambios de primer puesto.
- **Ponderación:** cada uno de los 250 ejemplos NP públicos de Enveda reparte una unidad de masa entre las 294 consultas con un núcleo gaussiano. El núcleo usa:
  - masa neutra (log-ratio / log 1,25);
  - mediana de picos (log-ratio / log 2);
  - modos iónicos (+1 si difieren);
  - familia de instrumento (+1 si difiere);
  - vía NPClassifier de la tabla LOTUS (+1 si ambas son conocidas y disjuntas).
- **Variantes:** una sin química y otra sin instrumento.
- **IC 95 %:** bootstrap por familia de andamio, 10 000 réplicas.

## Resultado principal (ΔMRR@25 frente a .531)

| Candidato | Uniforme | Enveda completo | IC 95 % Enveda | n efectivo | 1.º ganados / perdidos | Rescates |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| **Exp64** (FRNet + respaldo Exp19 + cola) | +0,0294 | **+0,0319** | [+0,012, +0,057] | 187 | 19 / 6 | 4 |
| FRNet + cola (brazo 1) | +0,0176 | +0,0177 | [+0,005, +0,034] | 187 | 11 / 3 | 4 |
| FRNet solo | +0,0170 | +0,0170 | [+0,004, +0,033] | 187 | 11 / 3 | 0 |
| Exp19 solo cola | +0,0004 | +0,0007 | [0, +0,0017] | 187 | 0 / 0 | 3 |

- Las variantes sin química y sin instrumento dejan el mismo orden y casi los mismos valores: Exp64 +0,030 a +0,032.
- **Control donante** (real menos donante, igual para los tres brazos con FRNet): +0,0085 uniforme [0, +0,019] y +0,0128 ponderado [+0,001, +0,029]. Con ponderación Enveda, la señal de FRNet supera al control donante.

## Estratos (ponderación Enveda)

| Estrato | n | FRNet solo | Exp64 | Brazo 1 | Solo cola |
| --- | ---: | ---: | ---: | ---: | ---: |
| NP con modo negativo | 164 | +0,016 [−0,005, +0,041] | +0,022 [+0,000, +0,048] | +0,017 | +0,001 |
| Sin [M+H]+ | 15 | 0 | 0 | 0 | 0 |
| >30 átomos pesados | 108 | +0,036 | **+0,073 [+0,021, +0,133]** | +0,038 | +0,002 |
| Glucósidos | 29 | +0,063 | +0,063 | +0,063 | 0 |
| Terpenoides | 54 | +0,019 | **+0,053 [+0,010, +0,113]** | +0,021 | +0,001 |
| Alcaloides | 21 | +0,030 | **+0,003 (2 ganados / 2 perdidos)** | +0,030 | 0 |
| timsTOF (instrumento Enveda) | 51 | +0,025 | +0,049 [+0,001, +0,108] | +0,026 | +0,001 |

## Composición: qué pinta tiene el test privado

Los 250 ejemplos públicos de Enveda son la mejor pista del test oculto. Se comparan con los paneles locales:

| Rasgo | Enveda (250) | Paneles 294 |
| --- | ---: | ---: |
| Instrumento | **100 % timsTOF** | 17 % timsTOF, 68 % QTOF, 15 % Orbitrap |
| Sin [M+H]+ (solo negativo) | **16 %** | 5 % |
| Alcaloides | **24 %** | 7 % |
| Shikimatos y fenilpropanoides | 25 % | 25 % |
| Terpenoides | 16 % | 18 % |
| Glucósidos | 13 % | 10 % |
| >30 átomos pesados | 30 % | 37 % |
| Masa mediana | 354 | 356 |

## Lectura

1. **Exp64 es el candidato más fuerte y robusto al transporte.**
   - Es el mejor en todas las ponderaciones.
   - Su ganancia se concentra en moléculas grandes y terpenoides.
   - Supera claramente al control donante.
2. **Debilidad común:** el 16 % de Enveda sin [M+H]+ no recibe ninguna mejora de ninguna capa (n local = 15). Es el hueco más grande. Ahí ninguna final ayuda ni perjudica.
3. **Riesgo específico de Exp64: los alcaloides.**
   - Pesan 24 % en Enveda y solo 7 % en los paneles.
   - En alcaloides, Exp64 empata (2 primeros ganados, 2 perdidos). FRNet solo y el brazo 1 ganan +0,030 (2 / 1).
   - Las pérdidas de Exp64 ahí vienen del respaldo de cabeza ICEBERG + ISDB, el mismo mecanismo que dio 0,522 en el público con Exp19.
   - Si el privado se parece a Enveda, el brazo 1 cubre justo ese riesgo.
4. **Exp19 solo cola** es casi neutro (+0,0007). Solo sirve como desempate a 0,531, no como mejora.

**Recomendación provisional para las 2 finales:** Exp64 + brazo 1 (FRNet + cola).
- Son complementarios: Exp64 es más fuerte en terpenoides y moléculas grandes; el brazo 1 no tiene la pérdida en alcaloides ni el riesgo de las cabezas ICE + ISDB.
- Se revisa con el panel de 63 (40 MFSA + 23 Myco timsTOF), que aporta más timsTOF, y con los públicos de 59612401 y 59612405.
