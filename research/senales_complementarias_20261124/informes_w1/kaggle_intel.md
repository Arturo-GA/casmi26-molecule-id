# kaggle_intel: foro y pestaña Code (lectura del 24-nov-2026, 16:36 UTC = 11:36 Perú)

**Método.** Usé el navegador integrado sin iniciar sesión y sin aceptar cookies. Leí Discussion ordenado por comentarios recientes (páginas 1–2, 40 temas, 16 abiertos) y Code por puntaje y por fecha (14 notebooks, solo markdown). Con el CLI de solo lectura saqué 100 notebooks por fecha, búsquedas de datasets y el top-20 del leaderboard; abrí además 16 páginas de datasets. Parto de `research/review_20261123/FORO.md` (23-nov, 00:15 UTC) y aquí va solo lo nuevo. Las fechas del foro son relativas (±1 día). Abreviaturas: D/ = https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/ · C/ = https://www.kaggle.com/code/ · DS/ = https://www.kaggle.com/datasets/.

## 1. Qué se reveló desde ~20-nov (hechos)

**Puntajes reales de la pestaña Code.** Kaggle muestra el mejor puntaje entre versiones; los títulos con «0.51x» no son puntajes.
- **0,509**: `ishankarnick/casmi26-lb-0-509-47-7m-virtual-natural-products` y tres clones:
  - `mizeroluckygall/…-virtual-np-tier` y `xinghe0124/casmi26-vt509-repro`;
  - `dennis6886/…balanced-acquisition-evidence`, que es la 0,509 con APRIOR 0,50 → 0,53 y da 0,509 (sin cambio).
- **0,509 (V63)**: `ozertuu/0-515-…` = Pablo v30 + capa VT. Los extras de Pablo empatan con kozykappa + VT.
- **0,506**: Pablo (V29; su V30 ya trae la VT, sin puntaje) y alexchilton.
- **0,505**: kozykappa; kchuang E290 (APRIOR puede cambiar el primer puesto) y E287 (NPX λ 0,70).
- **Negativos con número**:
  - `kozykappa/casmi-0509-vt-plus-npf`: prior de familia NP de las 250 en los puestos 2–25, sobre la 0,509 → **0,505**.
  - Prior de BPI de mathleteutd → 0,503.
  - `govindupadhyay1307/…-extlib2-multiband-lotus` → **0,489**.
  - ISDB-NP en los puestos 2–25: 0,459 → 0,450, según la ficha de su dataset.
  - Recuperación pura de biblioteca de arsen123 → 0,140, frente a ~0,52 en su panel local.

**Capa VT de Ishan** (copia local en `research/external/public_bases_20261124/`).
- Construcción: 45 transforms de un paso sobre 710.701 estructuras del pool dan 47,7 M derivados (~2.800 por molécula). Los puntúan 3 FPNet más un prior aprendido, y 2 scorers reordenan los 40 mejores.
- Reglas de mezcla: el primer puesto pide margen ≥ 1,5; los demás 1,0, con un máximo de 10 inserciones. Solo actúa en listas con biblioteca ≥ 0,825, cambio de ExtLib o espectro negativo.
- Ganancias por base: 0,492 → 0,500 · 0,495 → 0,497 · 0,500 → 0,501 · 0,505 → 0,509.
- Sondas en el «grupo débil» (aporta 0,127 de 0,500):
  - invertir sus listas da 0,006, así que **la respuesta está en el primer puesto o falta**;
  - reordenar por análogos de DreaMS: 0,500 → 0,472;
  - el top-25 de la capa: 0,000;
  - ordenar por vecinos de red o por taxonomía de LOTUS: 0,000.

**NPX de Kozykorpesh** (D/761171).
- LightGBM p(NP), COCONUT/LOTUS/NPAtlas frente a enveda-180: 0,501 → 0,505.
- Sin efecto: APRIOR reentrenado como el test, APRIOR con peso 0,75, limpieza.
- Su validación con MassBank/GNPS contradijo al leaderboard. Avisa de que hay datasets públicos con **pesos de demostración aleatorios**.

**alexchilton, 70 brazos** (C/alexchilton/casmi26-0-506-what-moved-the-board-70-arms).
- De 70 brazos de una perilla, 5 ganaron más de +0,002 (máximo +0,006, τ de ExtLib 0,85 → 0,80) y 39 perdieron (máximo −0,047).
- Brazos nuevos:
  - APRIOR puede cambiar el primer puesto: +0,001 (sobre 0,498) y **+0,004 (0,501 → 0,505)**;
  - _AP_LAM 1,0: −0,002;
  - retador por entropía espectral: +0,000;
  - recuperación con espectros de train: +0,000.
- Dice que su puntaje subió «ejecutando notebooks públicos nuevos de otros». El test visible coincide con train en 369 de 400 moléculas a coseno ≥ 0,995.

**davidczinege** (C/davidczinege/casmi26-validation-that-tells-the-truth).
- La documentación sola da MRR ≈ 0,8 en np-examples.
- En 300 productos naturales de train poco documentados, con sus espectros quitados de las bibliotecas, las capas públicas ayudan (0,560 → 0,579), igual que en el leaderboard.
- **167 de 182 líderes equivocados son isómeros de la misma fórmula**, con la respuesta en los puestos 2–4.
- Su reordenador del top-5 dio +0,07 en CV y en el leaderboard bajó de 0,498 a 0,433: los modelos públicos ya vieron esos espectros de train.

**Ishan Karnick (puesto 88)**, en D/758596: ignora diferencias menores de ~0,015 y conserva un pipeline propio si acierta moléculas que fallan los forks.

## 2. Qué ya es común y qué no está publicado

**Común: todo equipo entre 0,505 y 0,509 ya lo tiene.**
- Puntuación de candidatas: FPNet fold-safe, Engine 1/2, GLACIER/ICEBERG de MassSpecGym, scorers v1 + v80 / x1full / v2, consenso que protege al líder, frag_rescore.
- Priors en los puestos 2–25: documentación, masa −1,5 ppm, APRIOR, NPX, E180X.
- Red y bibliotecas: N-1c con D-L1; overlay de ExtLib (τ 0,80, cobertura en el puesto 2 a 0,72).
- Candidatas y orden: P5, FR 3-25, UNIQ, relleno con LOTUS, **VT**.
- Ensamblar notebooks públicos (Pablo + VT) no suma.

**En datasets públicos pero fuera de los mejores notebooks**, con evidencia débil o negativa: ISDB-NP, CR1 contrastivo, sidecar de NPClassifier, denovo-v3, c3gen, MS-GPT.

**Permitido, sin notebook ni dataset público:**
- el **atlas ICEBERG de PubChem**: la búsqueda «iceberg atlas» no devuelve nada;
- modelos de lenguaje como generadores o para pseudoetiquetas (interés de los puestos 25 y 94);
- generación de clase 3 con pesos reales hasta los puestos 1–2 (Heliosli publica pesos de demostración);
- recalibrar la masa por la corrección del electrón;
- la sonda de metano y la compuerta p1: el código de Heliosli es público, pero nadie informa de usarlas.

## 3. Declaraciones del anfitrión

**Test oculto** (página Data, verificada hoy).
- ~1.500 espectros de ~400 moléculas, mediana de 3 por molécula, todos de un Bruker timsTOF. Masa de 157 a 1.159 Da (mediana 348). Diez aductos, entre ellos [M+CH2O2-H]- y [M+Cl]-.
- Se descartaron los espectros con precursor inconsistente y los de pico base < 1.000 cuentas.
- Química declarada: productos naturales confirmados e hipotéticos, análogos y sintéticos plausibles. La proporción de clases está oculta.

**Clase 3** (D/761105, ~23-nov): «by definition need to be found by de novo generation (not database retrieval)».

**Partición público/privado.** No dan detalles; las tres clases están en ambas (D/748882). Quien pregunta cita 31 % / 69 %.

**Corrección del electrón** (D/746954, D/748882). Se aplicó **solo al test oculto**; para alinear train hay que «subtract 0.000548 Da from positive-mode m/z values».
- Nuestro E16 mide en train +1,90 ppm en positivo y +0,45/+0,63 en negativo.
- La 0,509 usa `MASS_CENTER = −1.5` ppm, ajustado con train.
- Inferencia: en el test oculto el centro estaría en ≈ −0,4 ppm, un desfase de ~1 ppm; vale ≤ 1 molécula.

**Puntuación** (D/748882): el scorer es el publicado (v13). Añadir candidatas válidas detrás de un primer puesto que no cambia nunca baja la fila.

**Regla NIST.**
- Prohibido todo lo entrenado con NIST (D/744470). GNPS-NIST14-MATCHES está permitido. Un checkpoint vale solo si sus datos excluyen espectros derivados de NIST (D/749217).
- ICEBERG y GLACIER de MassSpecGym están permitidos aunque la energía se imputara con NIST'20 (D/761105).
- También: DreaMS `ssl_model.ckpt` (D/760397), FRIGID oficial (D/746430), TabPFN v2/2.5, conteos PMID/Patent/SID de PubChem, LOTUS y NPAtlas, datos no comerciales (D/744470).

**Atlas ICEBERG** (D/745134, ~17-nov): sirve como biblioteca si se incluye el código, su lista de pertenencia vale como rasgo, y **«Predicted spectra that are available from ICEBERG without a NIST license are allowed to be used as training data»**. FORO.md no lo recogía.

**Reproducibilidad.**
- Se pueden usar pesos de terceros si se entregan el código de entrenamiento y los datos; basta con un «reasonable delta» (D/756893, D/753900, D/760397).
- Un derivado sin receta no se admite (D/749217).
- Los pesos FR de taeyangg4 sirven tal cual porque traen su script (D/746430, ~23-nov).
- Un final descalificado no arrastra al otro. El anfitrión recomienda seleccionar los dos finales a mano.

**Modelos de lenguaje** (D/760387, ~23-nov): sin procedencia de sus datos no son reproducibles.

## 4. Datasets públicos nuevos o relevantes

Criterio para saber si un dataset tiene versiones: el Data Explorer muestra «Version N». `heliosli/casmi26-frigid-e1`, que Kaggle rechazó el 24-nov como dataset sin versiones, solo muestra el tamaño. Este criterio sale de un único caso.

| Dataset | Contenido | Licencia | ¿Versiones? | Evidencia / riesgo |
|---|---|---|---|---|
| DS/hemantkumarbk/isdb-np-insilico-msms-library | 298 mil espectros CFM-ID de 149 mil NP de LOTUS; **105,9 M primeros bloques de PubChem** (comprobar pertenencia a PubChem sin conexión); scripts | CC BY 4.0 | V3 | −0,009 en los puestos 2–25 |
| DS/flyfish666/casmi26-ms-gpt-20261031-public-assets | MS-GPT: MLM sobre SAFE + **codificador MIST de NPLIB1** | Other (Apache-2.0 según el autor) | V1 | Sin puntaje; alternativa a FRIGID entrenada en productos naturales |
| DS/deepernet/casmi26-c3gen | Generadores de clase 3 (transforms, intercambio BRICS) con código | CC BY-NC-SA | V2 | Sin resultados |
| DS/godgod3/casmi26-denovo-v3 (copia de DS/heliosli/…) | Logits de FPNet + fórmula → SMILES | Unknown | godgod3 sí; **heliosli no** | Sin código de entrenamiento; no se sabe si los pesos son reales |
| DS/prvsiyan/casmi26-cr1-contrastive-weights | Codificador dual de picos frente a Morgan | CC BY-NC-SA | V1 | Panel NP +0,050 (canal solo de huella); sin dato de leaderboard ni código de entrenamiento; se parece a nuestro HR, negativo en el leaderboard |
| DS/kyuoma45/casmi26-t-extlib y otros cuatro | Pila regenerable: ExtLib de 276 mil espectros (GNPS + MassBank 2026.11), PubChemLite, COCONUT | CC BY / BY-NC-SA | V2 | Sus finales «compliant»: referencia de cumplimiento |
| DS/nakhun/casmi26-extlib2 | «Source C» de Pablo | Other, **sin descripción** | V1 | Procedencia desconocida: evitar |

También revisé `srinath2495` (MRR de validación 0,414), `n10705013/npclass-sidecar`, `lugal39995` y `develuse`: tienen versiones y no aportan evidencia. Los datasets de la VT tienen versiones: nuestro envío 58833337 sobre la 0,509 pasó el control.

## 5. Pistas sobre los equipos de 0,52–0,55

**Movimiento del top-20** (snapshot del 20-nov frente al CLI de hoy). En ese tiempo la base pública subió de 0,495 a 0,509 (+0,014).

| Equipo | 20-nov | 24-nov |
|---|---|---|
| Shehab Alshehabi | 0,552 | 0,554 |
| democat | 0,540 | 0,546 |
| Johnny Lee (nuevo) | — | 0,542 |
| Savko | 0,532 | 0,537 |
| pjmathematician | 0,515 | **0,531** |
| Jaret Arnold | 0,513 | **0,531** |
| Legends | 0,515 | **0,530** |
| HMC_Stevelee | 0,509 | **0,527** |

El puesto 20 pasó de 0,508 a 0,519.
- **Inferencia:** el grupo de 0,509–0,515 subió +0,010–0,018, al mismo paso que la base pública: apilan las capas públicas sobre ~+0,015–0,02 propio. Los cinco primeros apenas se movieron: probablemente tienen una tubería distinta.

**Lo que dicen en el foro:**
- istinetz (puesto 25) piensa afinar un modelo de lenguaje pequeño (Qwen 0,8B).
- tizawa3 (puesto 94) pregunta por pseudoetiquetas hechas con un modelo de lenguaje para estructuras ausentes de PubChem (clase 3).
- OncuKayalar (puesto 101) reentrena FPNet sobre train + COCONUT.
- Marco Pereira: las colecciones públicas están entre el 95 % y el 100 % dentro de PubChem; el límite es la cobertura.
- Nadie del top-20 publica métodos.

## 6. Lectura para la hoja de ruta (interpretación)

1. **La capa pública está saturada.** Desde el 22-nov todo prior nuevo en los puestos 2–25 dio 0 o negativo: NPF −0,004, BPI −0,002, APRIOR λ, NPX λ, ExtLib2 −0,017. Solo una fuente nueva de candidatas sumó (VT, +0,004). Hay que apostar por **candidatas que la VT no cubre** y por **evidencia entre isómeros con compuerta**, medidas con la sonda de metano antes de mover el primer puesto.
2. **Atlas ICEBERG**: es el mayor recurso permitido sin usar.
   - (a) Espectros de un modelo entrenado con NIST'23 para isómeros de PubChem (clase 2).
   - (b) **Maestro para nuestro codificador** espectro→huella, que hoy solo llega a Tanimoto 0,34 y alimenta GEN-INSERT.

   Límites: solo [M+H]+/[M-H]-, NCE de Orbitrap, WebDAV no comprobado. Precedentes negativos: FM-TAIL e ISDB.
3. **Generadores complementarios a la VT.** La VT vale 0 en el grupo débil, donde la respuesta falta. Alternativas: MS-GPT o FRIGID con el **MIST de NPLIB1**, c3gen, denovo-v3 (riesgo de reproducibilidad). Insertar en el segundo puesto es barato: toda la cola vale ~0,034.
4. **Isómeros en productos naturales.** 167 de 182 errores son de la misma fórmula. Validar con FPNet fold-safe más un conjunto NP poco documentado y el estrato NP de R10b.
5. **Masa**: centrar en ≈ −0,4 ppm o por polaridad. Es barato y vale ≤ 1 molécula: juntarlo con otro brazo.
6. **Finales**: tomar como modelo de cumplimiento a kyuoma45; evitar ExtLib2 y los pesos sin código de entrenamiento.

## 7. Límites y lo no verificado

- Revisé solo el top-20 de Code. Muchos notebooks recientes no tienen puntaje: rajrajak99 «Apex 512/514», dalezhong, kchuang E292/E295, jnliang e074/e075, youyouwou.
- No leí celdas de código ni descargué nada. No probé el WebDAV del atlas.
- **Discrepancia por revisar:** nuestro INVENTARIO dice «APRIOR con líder libre 0,498 → 0,459». Los brazos públicos dan +0,001, +0,004 y 0,000 (kchuang). Falta ver a qué variante se refiere.
- No consulté el estado de nuestro envío 58833337.
