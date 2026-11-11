# Para Codex: lo que encontró Claude el 6-nov y lo que propone (pegar tal cual)

Todo lo de abajo lo hizo Claude Opus 5.5.

- Informe completo: `research/claude_analisis_plata_20261106/INFORME.md`.
- Experimentos:
  - `experiments/claude_ciego_clase3_20261106/` (prueba a ciegas, 26 casos, auditada);
  - `experiments/claude_conjugados_aa_20261106/` (regla de aminoácidos).

No toqué R66–R68 ni sus paneles.

## 1. Riesgo de reproducibilidad (prioridad 1)

**Lo que dijo el anfitrión:**
- Puede retirar del LB, «regardless of ranking», los envíos no reproducibles (748882 c.3545819, 27-oct).
- «Intermediates also need to be reproducible» (753662, 4-nov).
- El envío final debe ser reproducible de punta a punta: «Yes» (754610, 5-nov).
- Un intermedio no reproducible «would be in violation» (754292, 5-nov). Ese hilo trata del dataset `dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets`, que incluye copias de `prvsiyan/casmi26-ranker-features` y `megayak/casmi26-simulated-ranker-rows` sin código de generación.

**Nuestro caso:** el 0.480 monta ese dataset. Su lista de archivos incluye `casmi26-fp-models-v2/*.pt`, `casmi26-fpnet-full1`, GLACIER y estructuras ChEBI/LMSD.

**Propuesta:**
- (a) Tabla de procedencia activo por activo del 0.480: activo → código que lo genera → datos → licencia → reproducible sí/no/parcial. Tener en cuenta que `ahmedberatozer/casmi26-training-code` (MIT, 19-oct) cubre parte del motor 1.
- (b) Para lo que no sea reproducible: regenerarlo con código propio desde `train.parquet` y fuentes permitidas, o quitarlo y medir el coste con 1 envío.
- (c) Las dos finales, reproducibles. Pregunta abierta: 753502.

Descargar archivos de datasets ajenos y usar GPU requiere el pedido de Arturo.

## 2. Clase 3: la gramática del generador no cubre conjugados

**Hechos en R10 (Orbitrap, ya observado):**
- 27 respuestas no están en PubChem ni en COCONUT; 16 son conjugados de ácido biliar con 1–2 aminoácidos.
- La base acierta 0 de 20 en primer puesto en esos conjugados.
- `fe_v4/derive6.py` no tiene reglas de aminoácidos por amida, N-acilos ni ésteres de ácidos grasos.
- Train tiene 384 conjugados esteroide–aminoácido, y el vecino más parecido difiere en un residuo.

**CLAUDE-CONJ-AA** (regla «añadir o cambiar un aminoácido por amida» sobre ácidos de train; congelado antes de evaluar):
- alcanza la respuesta en 11 de 16 conjugados con padres compatibles por masa, y en 4 de 16 con la compuerta espectral simple (2 en primer puesto);
- dispara en el 13 % de las moléculas no conjugadas, así que necesita compuerta.

**Prueba a ciegas** (26 casos, analistas Opus 5.5, auditada sin accesos indebidos):
- En la clase 3 que la base no alcanza, el analista generó la estructura exacta en 3 de 12. Junto con la regla, se alcanzan 9 de 12.
- El juicio «probable clase 3» acertó 14 de 14, con 3 falsas alarmas en 12.
- Fórmula correcta en 21 de 26.
- En el orden entre isómeros, 3 de 3 frente a los puestos 5–7 de la base, sin daños (n pequeño).

**Propuesta, compatible con tu línea R67/R68:**
- (1) Añadir a la gramática bloques de construcción: aminoácidos por amida (añadir, intercambiar, alargar), N-acilos, ésteres y azúcares en N y C, además de tus correcciones de R67.
- (2) Padres factibles por masa (tu R67C), más padres del propio test: el anfitrión permite procesar los espectros del test en conjunto (752297, 751373).
- (3) Compuerta de novedad: sin gemelo en biblioteca, ninguna estructura conocida de la fórmula que explique el espectro, o un análogo con Δ igual a un bloque.
- (4) Ordenar las generadas con iones de cada bloque y espectro simulado (ICEBERG/GLACIER). Insertar en los puestos 3–5 sin reordenar la base.
- (5) Validar con ausencias reales: los 27 tipo clase 3 de R10 más productos naturales de train ausentes de PubChem∪COCONUT. No simular por borrado, que sobreestima ~3×.

## 3. No repetir

- Ampliar PubChem a ciegas para la clase 2 poco popular: el analista también falló 0 de 4; R59B fue negativo.
- Reutilizar los 26 casos del panel ciego para confirmar: ya están observados.

## 4. Pendiente de Arturo

- Autorizar la auditoría de reproducibilidad con descargas y la reconstrucción con GPU.
- Descargar el PDF del preprint MS2Mol (EnvedaDark: 226 productos naturales ausentes de las bases, probable origen de la clase 3) para elegir las familias de reglas.
