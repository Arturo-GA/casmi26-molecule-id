# 06 · Fragmentación e isómeros: el cuello de botella

Cuando la respuesta está en la lista de candidatos y no queda primera, quien le gana
tiene su misma fórmula casi siempre (ver [`../FORUM.md`](../FORUM.md) §2). Masa,
fórmula y similitud de huellas ya no separan. Esta página reúne lo que se sabe sobre
la única evidencia que queda: **cómo se rompe cada estructura**.

Etiquetas: **[paper]**, **[LB]**, **[foro]**, **[lectura]** (inferencia nuestra) y
**[general]** (conocimiento estándar de espectrometría, no verificado en esta
revisión).

## 1. Reglas generales de fragmentación en ESI-MS/MS

- **Regla del electrón par.** Los precursores de electrospray (`[M+H]+`, `[M-H]-`) son
  iones de electrón par y tienden a perder moléculas neutras, dando fragmentos también
  de electrón par **[general]**. No es absoluta: ~10 % de los espectros de moléculas
  pequeñas contiene fragmentos radicales (Kong et al. 2025) **[paper]**. Caso típico:
  pérdida de CH₃• en metoxilos aromáticos.
- **Reordenamientos de hidrógeno.** MS-FINDER formaliza nueve reglas de reordenamiento
  de H durante la ruptura de enlaces en CID de baja energía, basadas en la regla del
  electrón par. Con ellas, rupturas de enlace más desplazamientos de H explican el
  78.4 % de 18 506 iones fragmento de MassBank y el 84.8 % de 36 370 de GNPS (Tsugawa
  et al. 2016) **[paper]**. El ~15–20 % restante son reordenamientos que ningún
  fragmentador por ruptura de enlaces va a explicar. Dos medidas más del mismo
  límite: CFM-ID no logra asignar una fórmula a 10 ppm al 42 % de los picos
  monoisotópicos de NIST-20 (Murphy et al. 2023), y las masas que FraGNNet puede
  generar cubren el 80–90 % de la intensidad real (`../PAPERS.md` §5).
- **Qué grupos funcionales dejan huella** (Levsen et al. 2007; 121 compuestos modelo,
  trampa de iones) **[paper]**:
  - pérdida característica y específica: COOH, COOCH₃ y SO₃H en modo negativo; NO₂ en
    ambos modos;
  - característica pero no específica: COOH en modo positivo;
  - sin pérdida que los delate: OH y NH₂ **aromáticos**.
  Es decir: los hidroxilos fenólicos, que son justo lo que distingue a muchos isómeros
  de flavonoides y antraquinonas, no se anuncian con una pérdida neutra.
- **Las pérdidas neutras son evidencia de presencia, no de ausencia** (MS2Analyzer,
  Ma et al. 2014; validado sobre NIST11 y MassBank) **[paper]**:

  | Pérdida | Subestructura | Especificidad | Sensibilidad |
  |---|---|---|---|
  | 146.058 | desoxihexósido | 99.4 % | 62.2 % |
  | 162.053 | hexósido | 99.8 % | 34.7 % |
  | 176.032 | glucurónido | 99.3 % | 85.7 % |

  Si la pérdida aparece, la subestructura está. Si no aparece, no se puede concluir
  nada. Algunas pérdidas verdaderas salen con abundancia muy baja (la de HCl, a menudo
  al 1 % del pico base): un piso de intensidad alto las borra.
- **Tolerancia para pérdidas.** MS2Analyzer recomienda una ventana de 0.005 u por
  debajo de 1 000 u. Hace falta: varios pares de pérdidas frecuentes en productos
  naturales comparten masa nominal y difieren en centésimas (calculado, ver
  [tablas/perdidas_neutras.csv](tablas/perdidas_neutras.csv)):

  | Par | Masas | Diferencia |
  |---|---|---|
  | hexosa / cafeoilo | 162.0528 / 162.0317 | 0.021 |
  | desoxihexosa / cumaroilo | 146.0579 / 146.0368 | 0.021 |
  | ác. hexurónico / feruloilo | 176.0321 / 176.0473 | 0.015 |
  | SO₃ / HPO₃ | 79.9568 / 79.9663 | 0.0095 |
  | CO / C₂H₄ | 27.9949 / 28.0313 | 0.036 |

## 2. Glicósidos y otros conjugados

- **O-glicósidos** pierden el azúcar entero al activarse; **C-glicósidos** tienen un
  enlace más fuerte y fragmentan el propio azúcar, dando una serie de pérdidas
  (Cooper et al. 2019) **[paper]**. Las rupturas cruzadas del anillo de un C-hexósido
  dan pérdidas de 120.042 (C₄H₈O₄) y 90.032 (C₃H₆O₃) **[general]**.
- Un O-glicósido a baja energía es casi un solo pico: el aglicón. Toda la información
  sobre el aglicón está en los picos pequeños o en las energías altas. Es el caso en
  que los pesos de intensidad fallan (ver [03](03-preprocesamiento-espectros.md), P7)
  y en que la búsqueda de análogos devuelve parientes del aglicón (ver
  [04](04-busqueda-y-analogos.md), §4).
- La posición del enlace C-glicosídico (6-C frente a 8-C) no cambia los fragmentos,
  solo sus abundancias relativas (Cooper 2019). Separar esos isómeros exige comparar
  **intensidades**, no presencia de picos.
- Los flavonoides se rompen por retro-Diels-Alder en el anillo C, dando iones del
  anillo A que informan de su patrón de sustitución; con 5,7-dihidroxilo, m/z 153.0182
  en positivo y 151.0037 en negativo **[general]**. Lista de partida en
  [tablas/iones_diagnostico.csv](tablas/iones_diagnostico.csv); validar cada ion
  contra train antes de usarlo.

## 3. La energía de colisión

Del test visible **[foro]**: fragmento medio ponderado / precursor = 0.64 a 20 eV,
0.44 a 40 eV, 0.36 a 60 eV. De NIST20 (Li et al. 2021) **[paper]**: la entropía pasa
de 0.7–0.8 por debajo de 15 eV a 1.8–2.5 por encima de 45 eV.

Qué da cada vista **[lectura]**:

- **20 eV**: precursor, pérdidas de grupos lábiles (agua, azúcares, acilos). Informa
  de la periferia y es la mejor para análogos.
- **40 eV**: rupturas del esqueleto. La más útil para comparar con espectros simulados.
- **60 eV**: iones pequeños y estables (anillos, cationes diagnóstico). Informa del
  núcleo, pero coincide con muchas moléculas sin relación.

Una feature del foro que separó isómeros en un subconjunto y no movió el ranking: la
"profundidad" de fragmentación según la energía (80.3 % de separación en isómeros,
4 moléculas de 249 cambiaron de puesto) **[foro]** (hilo [742055](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/742055)).

## 4. Fragmentación in-silico por ruptura de enlaces

**MetFrag** (Ruttkies et al. 2016) **[paper]**. Rompe enlaces del candidato hasta
profundidad 2 (por defecto) y puntúa cada pico explicado:

```
S = Σ_picos  (masa_relativa^α · intensidad_relativa^β) / (Σ energías de disociación de los enlaces rotos)^γ
α = 1.84   β = 0.59   γ = 0.47
```

Tres ideas dentro de la fórmula: los picos de **m/z alto pesan mucho más** (α ≈ 2),
la intensidad se comprime (β ≈ 0.6), y explicar un pico rompiendo enlaces fuertes
cuesta (γ).

**Lo que midió el foro sobre "MetFrag-lite"** (hilo [743254](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/743254); panel de isómeros de 241
moléculas `enveda-np-examples`, t pareada):

| Cambio | ΔMRR | t |
|---|---|---|
| rupturas de 2 enlaces pesan 0.6× las de 1 | +0.030 | +2.6 |
| intensidad lineal en vez de raíz | +0.017 | +2.0 |
| H de −2 a +3 en vez de −2 a +2 | +0.010 | +1.2 |
| tolerancia 0.005 Da en vez de 0.01 | +0.005 | +1.0 |
| los cuatro juntos | +0.065 | +4.6 |
| permitir rupturas de 3 enlaces | −0.031 | −2.1 |
| penalizar fragmentos alcanzables por muchas vías | −0.015 | −2.3 |
| pesos de propensión de enlace escritos a mano | −0.002 | −0.1 |
| restar una línea base de coincidencia al azar | ~0 | — |

- Fuera de muestra (cuatro paneles de otras librerías, n = 1 000) el efecto combinado
  es **+0.023 ± 0.007**, no +0.065: se habían ajustado los hiperparámetros sobre el
  mismo panel. En el LB no se vio (0.341 → 0.336).
- Lectura de sus autores: lo que informa es **cuántas rupturas necesita el candidato**
  (parsimonia), no qué enlace debería romperse.
- Otro equipo (truthseeking): con rupturas de un solo enlace no anular sobre ~10 000
  candidatos de PubChem, la respuesta entra al top-25 en el 16.7 % de las moléculas
  frente al 8.9 % del control (mismos candidatos contra otro espectro del mismo
  aducto); el segundo enlace lo empeoró (6.7 %).
- Sobre un ranker ya fuerte, el canal entero aporta +0.0025 a +0.004 y como elección
  entre los tres primeros no supera al azar (hilo [742055](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/742055)).

Qué no se ha probado en el foro **[lectura]**: el término de masa relativa de MetFrag
(α = 1.84). La variante "lite" trata igual un fragmento de m/z 80 que uno de m/z 300,
y los grandes son los que distinguen estructuras: dos isómeros comparten casi todos
sus fragmentos pequeños. También falta el peso por rareza del fragmento dentro del
grupo de candidatos (el que explica un pico que solo el 3 % de los candidatos puede
explicar vale más), que es la pregunta abierta del propio truthseeking.

## 5. Simuladores de espectro: lo que sí separó isómeros

En vez de preguntar "¿puede este candidato explicar estos picos?", predicen el
espectro completo del candidato, **intensidades incluidas**, y lo comparan con el
medido. Es la única evidencia del LB público que funcionó para isómeros. El detalle
de cada modelo está en [`../PAPERS.md`](../PAPERS.md) §5 y el de cómo los encadenan
los notebooks en [`../PUBLIC_PIPELINES.md`](../PUBLIC_PIPELINES.md) §3; aquí va solo
lo necesario para las reglas.

| Modelo | Qué reporta su paper | Pesos utilizables |
|---|---|---|
| ICEBERG (Wang et al. 2025) | 40 % top-1 y 92 % top-10 en `[M+H]+` de NIST'20; 46 % top-1 y 86 % top-10 en MassSpecGym; consciente de energía y polaridad | los entrenados con MassSpecGym |
| GLACIER (arXiv 2606.29161) | MassSpecGym: 69.95 % top-1 por masa y **49.88 % top-1 entre candidatos de la misma fórmula** (ICEBERG 2.0: 63.95 % y 44.35 %); 368.7 espectros/s por GPU frente a 46.4 | los entrenados con MassSpecGym |
| CFM-ID 4 (Wang et al. 2021) | reglas escritas a mano para acilcarnitinas, flavonas, flavonoles, flavanonas y glicósidos de flavonoides, además del modelo aprendido | permitido por el host |
| FIORA (Nowatzky et al. 2025) | supera a ICEBERG y CFM-ID en calidad de predicción según sus autores | sin consultar al host; revisar antes con qué datos se entrenó |

Contexto del mismo benchmark: en el reto "misma fórmula" de MassSpecGym, los baselines
del paper original eran 3.06 % (azar), 4.42 % (DeepSets) y 9.57 % (MIST, predictor de
huellas). Los simuladores están en otro orden de magnitud para esta tarea concreta.

Cómo se usan en los notebooks públicos **[LB]**:

- solo reordenan **dentro de cada grupo de la misma fórmula**; el grupo conserva su
  bloque de posiciones en la lista;
- `z(score del ranker) + w·z(ICEBERG) + w·z(GLACIER)`, con z calculado dentro del
  grupo; `w` = 1.0 (v29) o 0.5 (Gluzdov);
- apagar ICEBERG: −0.013; duplicar su peso: −0.002;
- GLACIER solo sobre espectros `[M+H]+`: +0.006 frente a usarlo en todos;
- para moléculas sin cobertura del simulador, un conteo simple de picos explicables
  hace de sustituto;
- no amplían el pool: solo reordenan lo que ya está.

Cada una de esas cifras está por debajo del ruido del LB público (±0.016 entre dos
envíos), y el resumen del notebook v44 atribuye valores algo distintos a las mismas
palancas (`../PUBLIC_PIPELINES.md` §1). Lo creíble es el conjunto, no cada paso.

Límites:

- Necesitan GPU. El notebook público completo (dos motores + ICEBERG + GLACIER) tarda
  4–5 h en una T4 sobre el test oculto según su autor (2 h 15 min con dos T4 según
  el log del notebook v44). **Este repo es solo-CPU por decisión propia,
  no por regla**: el límite es 9 h de CPU o de GPU.
- Están entrenados con Orbitrap y QTOF de librerías públicas, no con timsTOF, y casi
  solo con `[M+H]+`: fuera de ese aducto los notebooks apagan GLACIER. El modo
  negativo es además más difícil de predecir (3DMolMS: coseno 0.691 en `[M+H]+` y
  0.478 en `[M-H]-`). Afinarlos con `train.parquet` es la propuesta E22 de
  [`../BACKLOG.md`](../BACKLOG.md).
- GLACIER no modela reordenamientos que cambian la conectividad de átomos pesados.
- Un participante midió ICEBERG como feature aprendida en el estrato de > 100
  candidatos: +0.0015 **[foro]**. Como desempate dentro de la fórmula rinde; como una
  feature más del ranker, no.

Idea del foro sin resultado publicado (hengck23): entrenar un predictor propio
SMILES → espectro con `train.parquet`. Ventaja potencial **[lectura]**: `enveda-180`
tiene 1.15 M de espectros timsTOF con energías 20/40/60 eV; un simulador ajustado con
ellos predeciría intensidades en el estilo del instrumento del test, que es lo que
los pesos de MassSpecGym no tienen.

## 6. Lo que se probó para separar isómeros y no funcionó

Siete intentos de un mismo equipo, medidos de forma marginal sobre su ranker (hilo
[742055](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/742055)) **[foro]**: canal de fragmentos (+0.0037), puntuación de conectividad (0 de
10 particiones positivas), filtro de fórmula/subfórmula (peso 0 en 10 de 10),
profundidad por energía (4 moléculas de 249), pérdida neutra base (la verdad alcanza
su propia pérdida base el 45.4 % de las veces frente al 18.6 % de los señuelos, pero
falla su propia prueba el 54.6 %), ICEBERG como feature (+0.0015), infactibilidad de
corte de anillo (−0.0018).

El patrón, en sus palabras: una separación real en una cohorte seleccionada y nada
cuando compite con la probabilidad del ranker, porque la feature discrimina en un
tercio o la mitad de los pares y el ranker ya acierta en casi todos esos.

Dos avisos metodológicos del mismo hilo:

- Un AUC sobre una subpoblación seleccionada no es un MRR.
- Un control tiene que diferir en la única propiedad que se prueba y poder fallar.

## 7. Aprender a separar isómeros

**JESTR** (Kalia et al. 2025) **[paper]**. Aprendizaje contrastivo espectro–molécula
en un espacio común; ordena candidatos por coseno. Su aporte útil aquí es la
**regularización con candidatos de la misma fórmula**: trae de PubChem moléculas con
la fórmula del objetivo y entrena al modelo para alejarlas del espectro. La activan
solo en el último 3 % de las épocas, con peso del 10 %. Mejora el rank@1 entre 0.5 % y
37 % según el dataset.

**GLACIER** usa lo mismo como "ajuste contrastivo": negativos muestreados de PubChem y
por mutación aleatoria.

Para nosotros **[lectura]**: los negativos con los que se entrena cualquier modelo
(huellas, ranker, simulador) deberían ser **isómeros de la misma fórmula**, no
moléculas al azar de la ventana de masa. Un ranker entrenado contra señuelos de otra
fórmula aprende a hacer lo que la masa exacta ya hace.

## Reglas

- **F1.** Medir todo cambio de ranking en un **panel de isómeros de la misma fórmula**
  (ver [08](08-validacion.md)), no solo en MRR global.
- **F2.** Añadir un simulador de espectro (pesos de MassSpecGym) como desempate
  **dentro del grupo de fórmula**, con z-score por grupo. Es la palanca con más
  evidencia en LB.
- **F3.** GLACIER solo en `[M+H]+`.
- **F4.** MetFrag-lite: ruptura de 2 enlaces penalizada (0.6×), intensidad lineal,
  0.005 Da, H de −2 a +3, sin tercera ruptura. Probar el peso por masa relativa
  (α ≈ 1.8) y el peso por rareza dentro del grupo de candidatos.
- **F5.** Pérdidas neutras con fórmula como evidencia positiva únicamente; tolerancia
  ≤ 0.005–0.01 Da; piso de intensidad bajo para este canal.
- **F6.** Para isómeros de posición, comparar intensidades relativas entre energías,
  no presencia de picos.
- **F7.** Entrenar con negativos de la misma fórmula.
- **F8.** Reconsiderar la restricción solo-CPU: la GPU está permitida y los
  simuladores la necesitan.
