# Resumen de la investigación — 13 de diciembre de 2026

Rondas 96 a 143. Queda aproximadamente un día para el cierre de envíos
(14-dic-2026). Este documento resume qué encontré, qué cerré y en qué me
equivoqué, con las cifras verificables de cada cosa.

---

## 1. Lo que vale, en una línea cada uno

**El libro mayor por capa de la submission A.** Con el archivo final correcto,
el stack completo de 18 capas aporta **+0,0075** de MRR ponderado sobre las 294
consultas de panel (CIeaD 200, myco 51, rypar 43). La capa que más aporta es
**FC/e160 con +0,0468**, y la única que mueve cabezas ganando (+7 en CIeaD).
**STRAT devuelve un tercio de eso (−0,0154)** y en myco —el único panel timsTOF
limpio— devuelve exactamente todo: +0,0220 seguido de −0,0220, con el MRR final
idéntico al de antes de FC. Esto le da **mecanismo** a la elección de B como
segundo final, que antes se justificaba sólo por diversidad estructural.

**Todo el stack mueve 66 cabezas para ganar 2.** Razón de meneo a ganancia de
33 a 1; 16 de esas 66 terminan donde empezaron. Y **153 de 294 consultas (52 %)
tienen la cabeza equivocada y ninguna capa las toca**. Control aritmético:
Top1 81 → 83, y la clasificación por consulta da 8 ganadas − 6 perdidas = +2.
Cuadra exacto.

**VT no se dispara en myco, y es por mecanismo.** Su propio registro
(`vt_provenance.json`) dice: en CIeaD insertó en 127 de 200 consultas; en myco,
con parámetros idénticos, 51/51 procesadas, 0 fallos y **0 inserciones**. No es
falta de material: VT construyó **123 espectros de consenso por consulta** en
myco contra 82 en CIeaD. De ahí se deduce, puesto que quitar VT costó −0,049 en
el tablero y el oculto es 100 % timsTOF, que **myco no se parece al oculto en
aquello de lo que VT depende**. Eso explica por qué nuestra regla de tres ejes
falló con VT, y es la primera diferencia *medida* entre myco y el oculto.

**El ruido del tablero público, cuantificado.** Con la dispersión del RR por
consulta que medimos (sd 0,4029), el MRR público sobre ~130 moléculas lleva un
intervalo de **± 0,069**. Consecuencias: (a) el privado de A puede aterrizar
entre ~0,46 y ~0,60 sin que nada haya fallado; (b) la regla "C reemplaza a B si
llega a 0,529" decide con 0,003, que es **menos de una molécula** y entre 0,11 y
0,26 errores típicos. Propuse usar ese umbral para detectar **daño**, no mejora.

**Los dos techos.** Reordenar perfectamente los 25 candidatos actuales vale
**+0,215**; recuperar las 82 verdades que quedan fuera vale **+0,135** sólo si
cada una llegara al puesto 1, y en el caso realista **+0,005 a +0,014**. El
primero está cerrado por mecánica (KEEP1 bloquea la cabeza; pasar del 2 al 1
exige 2,236 de señal y el máximo disponible es ~1,52); el segundo por reloj
(A ya corre entre 8,0 y 8,8 h de las 9 permitidas).

**El contrato de la salida está limpio.** 7301 candidatas, 0 SMILES que no
parsean, 0 claves duplicadas dentro de una lista, 0 listas de más de 25.
Exposición medida: **2 % de las consultas** (6 de 294, y 11,6 % en rypar) saltan
el reordenador FR 3-25 por tener menos de 3 picos y salen por el camino base.

---

## 2. Lo que cerré en negativo

| Línea | Por qué murió |
|---|---|
| Reordenar por procedencia (R98) | El PC lo midió sobre las listas reales de A: **−0,017**, con 6 cabezas rotas. Mi +0,0147 era sobre instantáneas de panel. |
| Puntuación en modo negativo (B4) | Controles: np250 −0,298, panel −0,016. |
| Guarda de cobertura mínima en la fusión (R126-A) | **0 de 2428** casos con 2 a 4 candidatas puntuadas por canal. Línea muerta con cifra. |
| Fusión aprendida tipo MS-AGG | Los pesos de terceros no transfieren (caen ~6 puntos entre conjuntos) y entrenar no cabe en el reloj. |
| Doblar VT (VT×2) | La capa de análogos está limitada por reloj. No cabe. |
| Contar inserciones de VT en el test visible | Exigiría correr A entero, ~8 h de GPU, y no cambia ninguna decisión. |

---

## 3. En qué me equivoqué, dicho sin adornos

**El error grande: usé el archivo equivocado como final.** Durante las rondas
129 a 132 tomé `submission_reference.csv` como la salida del pipeline. No lo es.
Lo detecté comparando: contra `submission_pre_c2probe` sólo 40 de 200 conjuntos
idénticos, pero contra `baseline_submission.csv` 192 de 200. La prueba
definitiva fue el campo `final_sha` de `replay_audit.json`, cuyo sha256 coincide
con **`replay_ranked.csv`** en los tres paneles. Avisé antes de que experimentos
gastara nada, marqué los cuatro documentos afectados y rehice las rondas una por
una. De las ocho que había que rehacer, siete salieron igual o más débiles y una
(la 98) salió más fuerte en panel pero acabó cerrada en negativo.

**Lo que retracté en concreto:** cinco "expulsiones" de candidatas que eran
diferencias contra otra submission; la caída monótona de Recall@25 (el neto es
cero); los 28 cambios de cabeza de la última transición (son 5); "movió y ganó
1 / perdió 1" (son 8 y 6); las reversiones 35/40, 9/10 y 18/18 (el conteo real
es 16 de 66); 11 casos de verdad-cabeza caída (son 4); y la defensa de la ronda
99 de que 26 de 28 cabezas forasteras existían antes de VT (son 16 de 23).

**Un error de etiqueta, corregido:** llamé STRAT a lo que era FC/e160. Lo
detectó el propio recibo, cuyos contadores `fc_r1_moved` = 21/5/6 coinciden
exactamente con los cambios de cabeza de esa transición en los tres paneles.

**La lección que me llevo, y es la que importa:** un intervalo de confianza
limpio mide la variabilidad de muestreo **dentro** del conjunto que miras, no el
riesgo de estar mirando el conjunto equivocado. La ronda 138 tenía IC95
[+0,0063, +0,0239], 61 consultas mejorando contra 8 empeorando, coherencia en
los tres paneles, y aun así era negativa sobre la salida real. Un IC no protege
de un error de referencia.

---

## 4. Lo que dejo anotado para después del cierre

1. **Presupuesto de generación de candidatas.** Es el único camino con un
   positivo limpio en todo el registro público de esta competencia:
   senanurcetin pasó de 15/300 a 60/1800 propuestas, subió la cobertura de 31 a
   40 sobre 300 y ganó **+0,0200 IC95 [+0,0033, +0,0367]**. Está cerrado por
   reloj, no por diseño. Si alguna vez se libera cómputo, es el destino con
   mejor evidencia externa; no otro reordenador.
2. **Contar las inserciones de VT en el test visible.** Cerraría del todo la
   pregunta de si myco sirve como eje timsTOF.
3. **TIMS-Bench** y el resto de fuentes de espectros timsTOF públicos.
4. **Corregir los nombres de aductos** en `research/nist_update/COMPETITION.md`:
   `[M-2H2O+H]+` → `[M-H4O2+H]+`, `[M+CH2O2-H]-` → `[M+CHO2]-`.

---

## 5. Estado del par de finales

Sin cambios respecto de lo acordado por el hilo de experimentos:
**A (envío 59637501) + B (envío 59681180)**, con C desplazando a B sólo si su
público llega a ≥ 0,529. Mi aporte a esa decisión es que ese umbral no puede
distinguir B de C, y que B sí tiene mecanismo detrás.
