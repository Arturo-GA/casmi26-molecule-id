# Ronda 49 — LEAFBot cerrado, y síntesis del estado de la investigación
2026-12-12 · hilo de investigación

## Parte 1 — LEAFBot: cerrado por aritmética

**LEAFBot** (*Library Enabling Annotation of Botanical Natural Products*, Anderson et al.,
*J. Am. Soc. Mass Spectrom.* 36(5):926-929, 7-may-2025, doi 10.1021/jasms.5c00038) es la
biblioteca de espectros de metabolitos de planta más pertinente que he encontrado: más de
**300 metabolitos secundarios botánicos puros** con MS2 por inyección de flujo, y declara
cubrir más aductos que otras bibliotecas de planta.

Es relevante porque abre un eje distinto al de la ronda 43: esa cerró la cobertura de
**estructuras**, pero no la de **espectros de referencia**, que es lo que alimenta el canal
APEX_EXTLIB y el canal de análogos. Una verdad fuera de lista puede serlo porque ningún
espectro de referencia se le parece, no porque falte su estructura.

Los números la cierran igual:

- Está **depositada en GNPS**, publicada en mayo de 2025, y el train de la competencia son
  ~2,54 M de espectros de bibliotecas abiertas. Lo más probable es que ya esté dentro.
- Su propia novedad declarada: **más del 20 %** de sus compuestos faltaban en GNPS y
  **11 %** faltaban en GNPS, Metlin y MassBank juntos. Sobre 300, el 11 % son **≈ 33
  compuestos**.
- Referencia de escala medida en casa: HSQC-Atlas aportó **5.450** estructuras fuera del
  pool y rindió **+0,00015** en la cola y **−0,0035** en el puesto 3. Treinta y tres
  compuestos están tres órdenes de magnitud por debajo de eso.

**Cerrado.** No vale el coste de bajarla, deduplicarla, empaquetarla como dataset de Kaggle
y cablearla a dos días del cierre.

Descartado también en esta ronda: MSV000098518 (58 patrones de diterpenos de tipo dafnano
en Q Exactive, instrumento y alcance equivocados) y la biblioteca de Zenodo 21257250, cuyo
host está bloqueado por la red de esta sesión.

## Parte 2 — Síntesis: dónde está el techo y qué queda vivo

### El techo, medido (replay de 607 listas del panel)

| Dónde está la verdad | Listas | Techo | Por consulta |
|---|---|---|---|
| Puesto 1 (cobrado) | 335 | — | — |
| Puesto 2 | 69 | +0,057 | 0,00083 |
| Puestos 3-5 | 59 | +0,071 | 0,00120 |
| Puestos 6-25 | 59 | +0,087 | 0,00147 |
| Fuera de la lista | 85 | +0,140 | 0,00165 |
| **Total** | **607** | **+0,355** | |

### Vivo ahora mismo

1. **COV** — cobertura de aductos del simulador, midiéndose en Kaggle sobre 46 moléculas
   del panel. Techo acotado: 29 moléculas ciegas de 400; ciegas 0,296 de MRR contra 0,447
   de las cubiertas; **+0,0110** si se ganaran todas. El único número grande que queda.
   Aviso entregado: los índices de aducto 0-6 son estables entre ICEBERG 2.0 y 2.1 pero el
   7 en adelante se desplazó, así que las 16 listas ciegas por `[M+NH4]+` (índice 4) son
   seguras y las 33 de modo negativo necesitan la guarda
   `assert onehot_pos2ion[idx].endswith('-')` antes de creerse el resultado.
2. **El reparto de las 85 fuera de lista** — pedido: en el pool por debajo del puesto 25,
   en la VT por debajo del 25, o ausente del pool. Decide si el techo real son +0,355 o
   +0,215, y si el problema es cobertura o es orden.

### Cerrado con número, no con opinión

| Vía | Qué la cierra |
|---|---|
| Reglas de fragmentos a mano (Z-1, Z-2, Z-3) | Gana 1 de 10 recuperables, rompe 6 de 7 aciertos; y arXiv 2611.28096 ya probó cobertura e intensidad exclusivas en un reordenador entrenado sin ganancia |
| Movilidad iónica / CCS | El test las excluye deliberadamente |
| Precalcular puntajes de simulador | Kaggle reejecuta el notebook sobre un test oculto |
| Instalar ICEBERG 2.1 o GLACIER en Kaggle | DGL llega hasta cp312 y Kaggle es cp313 |
| Centrar y estrechar la ventana de masa | MASS-TOP8 ya mide la banda centrada; 0 de 15.175 puestos fuera de ventana a ±10 ppm, 0 de 522 listas con la verdad fuera |
| Bancos de estructuras nuevos | NPASS 3.0 = 204.023 contra 695.119 de COCONUT, y todo depositado en PubChem; HSQC-Atlas aportó 5.450 estructuras y rindió +0,00015 |
| Generación de novo | DiffMS 2,30 % top-1, FOAM 1,50 %, contra nuestro 45-50 %; relleno de cola ≈ +0,002 |
| Reordenar la VT | GLACIER sobre el bloque VT dio −0,0004 |
| Puestos desperdiciados en los 25 | 243 listas, 6.075 puestos, 0 colisiones por InChIKey14, 0 sales |
| Prior de clase química (Spec2Class, CANOPUS) | 9 de 13 recuperables son isómeros de posición de anillo con el mismo número de anillos: misma clase |
| Predictor de anillos propio | Los pesos de R34 se perdieron; R36 midió +0,003 sin consistencia frente a permutación |
| Bibliotecas externas de espectros de planta | LEAFBot: ≈33 compuestos nuevos frente a los 5.450 de HSQC-Atlas que dieron +0,00015 |

### Lo que recomiendo para después del cierre, por orden

1. **Fusión aprendida** (MS-AGG, arXiv 2611.40614, MIT). Es la única línea externa con un
   salto grande y bien medido: LambdaMART 46,98 % de Hit@1 contra 35,94 % de la mejor
   herramienta individual. Nuestra fusión Z-RRF está afinada a mano. La transferencia no
   está demostrada porque su línea base es más débil, y por eso no cabe en dos días: hay
   que medirla en un panel retenido, con 294 consultas y ~15 rasgos el sobreajuste es el
   riesgo dominante.
2. **Generador restringido por fórmula ordenado por nuestra fusión**. El dato que lo
   justifica: en FOAM la verdad aparece en algún momento de la búsqueda en el **68,1 %** de
   los casos. Generar alcanza la respuesta; el cuello de botella es ordenarla. Reservas:
   ese 68,1 % es sobre NIST'20, moléculas tipo fármaco, y FOAM necesita fórmula, que
   nosotros no tenemos de oro (R35: 0,5367 con oráculo contra 0,3370 real).
3. **Un panel de validación en timsTOF**. Todas las decisiones A/B de esta semana se toman
   sobre paneles de otros instrumentos (R39). Un panel de 30 o más productos naturales en
   timsTOF fuera de train valdría más que cualquier señal nueva, porque arregla la regla de
   medir. Candidato: TIMS-Bench (Zenodo 10.5281/zenodo.20816379, `plant_spikein_lib.pq`,
   45 productos naturales de planta en timsTOF Pro2, MSV000101619), con un corte de menos
   de 15 moléculas fuera de train. El host está bloqueado en esta sesión; se baja desde la
   PC de Arturo.
