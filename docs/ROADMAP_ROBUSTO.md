# Roadmap: señales para una solución robusta de CASMI

**Objetivo vigente desde el 1-nov-2026: medalla de plata.** El cronograma basado
en R10/R11 y la clasificación actual está en
[CRONOGRAMA_PLATA_20261101.txt](CRONOGRAMA_PLATA_20261101.txt).
La pausa del cierre histórico que aparece abajo ya fue revocada por Arturo;
consultar `experiments/STATUS.txt` para el estado de las ejecuciones actuales.

**Prioridad actualizada el 29-oct-2026 por Arturo:** investigar una contribución
especializada que se integre con futuras bases públicas, evitando orientar el
trabajo a microajustes del leaderboard. El orden estratégico vigente está en
[ESTRATEGIA_INVESTIGACION.txt](ESTRATEGIA_INVESTIGACION.txt). Los resultados y el
orden de trabajo que siguen documentan el cierre histórico del 5 de octubre.

Fecha de cierre: 5 de octubre de 2026, hora de Perú. **Trabajo experimental pausado por Arturo.**
Este documento propone trabajo futuro; no autoriza ejecuciones ni submissions.
Estado y resultados: [CIERRE_20261005.md](CIERRE_20261005.md).

## Punto de partida y objetivo

Tenemos un baseline ejecutable basado en V29 que obtuvo **0.397 público**. E9, con
nuestro reordenamiento por parsimonia, y E10, sin él, obtuvieron el mismo valor
mostrado. No hemos reproducido el 0.415 anunciado por el notebook de origen ni
demostrado una mejora propia sobre 0.397. E11 compara el checkpoint principal A
con `full1`; su evaluación seguía pendiente al cierre.

Buscar una medalla exige que una mejora sobreviva a moléculas, instrumentos y
fuentes nuevos, además del test privado. No conocemos el umbral final de medalla
ni podemos asignar una probabilidad seria de conseguirla con estos experimentos.
Un título de notebook o su medalla de votos tampoco acredita una medalla de la
competencia. El objetivo operativo será mejorar MRR@25 fuera de muestra con
evidencia reproducible y conservar esa mejora en un envío de confirmación.

La apuesta principal es **ordenar mejor candidatos plausibles, especialmente
isómeros, usando evidencia espectral complementaria**. La generación queda como
canal condicionado a su cobertura y al daño que pueda causar al ranking existente.
Antes de entrenar más, hay que poder medir qué parte de los errores corresponde
a ausencia del candidato, poda, isomería, aducto o dominio instrumental.

## Qué aprendimos de las ideas de Arturo

| Idea | Evidencia propia | Cómo orientarla ahora |
|---|---|---|
| Encontrar familias/patrones antes de identificar | E1 predice motivos con señal espectral; E2 ayuda en un catálogo de fórmula verdadera, con límites de generalización | Usar probabilidades de motivos/familias como señales suaves del ranker; no eliminar familias completas por una predicción incierta |
| Aprendizaje no supervisado | El preentrenamiento enmascarado de E1 no mostró ventaja consistente sobre el supervisado | No repetir el mismo piloto a mayor escala; probar otra tarea solo si mejora transferencia entre fuentes con el mismo presupuesto |
| Energía y estabilidad de fragmentos | E3 no demostró ventaja de conservar el orden de energía en su métrica primaria | Medir curvas de aparición/desaparición por aducto e instrumento; intensidad o energía alta no equivalen directamente a fuerza de enlace |
| Localizar dónde cambió una molécula | E4b/E5 dan señal en pocos pares conocidos; no tuvieron cobertura de naturales | Evaluar candidatos recuperados a ciegas, con suficientes alternativas posicionales; contar consultas sin análogo en el resultado global |
| Recuperar/generar estructuras no vistas | E6/E8 favorecen m/z + pérdidas neutras, sobre todo en el panel natural | Integrar primero como evidencia adicional, medir complementariedad con V29 y daño al top-1; no extrapolar MRR del generador al sistema completo |
| Fragmentación parsimoniosa | E9 = E10 = 0.397 público mostrado | La heurística probada no tiene ganancia demostrada; estudiar cobertura, activación y redundancia antes de tocar el peso |

## R0. Congelar el control y resolver la medición pendiente

**Estimación futura: 1–3 h de trabajo de auditoría; sin GPU.**

1. Consultar el resultado final de E11 `56862981`, sin reenviarlo. Comparar contra
   E10 `56860334`, documentando precisión del puntaje y límites del público.
2. Conservar E10 como control congelado. Si A mejora, tratarlo como candidato a
   nuevo control, no como ganador robusto por una única observación pública.
3. Fijar fuente, hash, versión de notebook, versiones de datasets/checkpoints,
   licencias, wheel y ambiente. Los slugs solos no fijan versiones. Los hashes de
   código y manifiestos existentes no prueban el hash de todos los pesos remotos.
4. Guardar un diagnóstico por consulta y etapa: número de candidatos, claves
   canónicas, procedencia, rangos antes/después, canales disponibles, tiempo,
   aducto y razón de fallback. No guardar respuestas por `molecule_id` para inferir.
5. Separar pruebas de carga de evaluación: las dos consultas visibles de E9–E11
   verificaron componentes, no calidad en 400 moléculas. La rama de prueba produce
   relleno fuera de esas consultas; la ejecución oculta debe reconstruir todo.
   Añadir comprobaciones de cobertura total al modo de evaluación, sin inferirla
   de un JSON marcado PASS.

**Puerta de salida:** ejecución offline reproducible, componentes esperados activos,
contrato de salida correcto y trazabilidad suficiente para explicar cada cambio.
No gastar un envío para reproducir otra vez un resultado que ya está medido.

## R1. Validar el pipeline completo sin contaminación

**Prioridad máxima. Estimación: 2–4 días de implementación y auditoría; piloto de
30–60 min en CPU a un hilo, o 20–40 min de Kaggle GPU si requiere inferencia.**
Son presupuestos propuestos, no mediciones ni autorización para ejecutarlos.

- Una función de identidad compatible con el scorer: canonicalización indicada
  por la competencia, tautomería/estereoquímica e InChIKey14 con RDKit fijado.
  Deduplicar candidatos usando esa misma función; medir puestos liberados.
- Separar entrenamiento, selección y evaluación por identidad canónica. Para C2
  retirar TODOS los espectros de la estructura consultada de todas las librerías.
  Un holdout solo por `ingest_lib` no basta. Añadir un panel por scaffold y otro
  por fuente/instrumento; agrupar intervalos por familia cuando haya dependencia.
- Los checkpoints externos pueden haber visto el panel: `full1` no sirve para
  demostrar generalización en estructuras de su entrenamiento. Usar pesos de
  procedencia verificada y folds excluidos, o construir un modelo equivalente
  sin esas estructuras. Si no puede probarse, etiquetar el resultado como
  diagnóstico contaminado y no emplearlo para elegir arquitectura.
- Mantener los paneles E1–E8 como exploratorios: ya se han reutilizado. Congelar un
  panel nuevo de confirmación antes de ajustar más. No llamar independiente al
  panel natural de 250 estructuras si el modelo o el ajuste ya lo vio.
- Medir C1 (estructura con referencia, fuente de consulta retirada), C2 (sin
  espectros propios, estructura en pool), C2x (fuera del pool pequeño, en el
  ampliado), ISO (rivales de igual fórmula) y C3 simulado (estructura fuera de
  todos los pools). C3 simulado no sustituye novedad química real.
- Obtener el ranking de V29 completo sobre cada panel. Una prueba con fórmula
  verdadera se etiqueta **oracle** y solo diagnostica un techo; la evaluación
  principal parte de precursor, aducto y espectros observados.

**Entregables:** manifiestos disjuntos, procedencia de pesos, predicciones por
consulta, retención en cada poda, MRR@25, top-1/top-5/recall@25, intervalos pareados,
tiempo y cobertura por canal. Categorías de error: ausente del pool, eliminado,
fuera del top-25, isómero mal ordenado y fallo técnico.

**Puerta de salida:** ninguna fuga conocida, evaluación automática común para
control y variantes y un control negativo que empeore al permutar espectros.
Si esto falla, detener la búsqueda de hiperparámetros.

## R2. Buscar información que V29 todavía no aprovecha

**Estimación: 1–2 días; reutilizar candidatos y predicciones cacheadas.**

V29 ya combina huellas, análogos, fragmentación, PubChem, popularidad, ICEBERG y
GLACIER. Añadir otra suma parecida puede no aportar nada. Antes de entrenar:

1. Medir cuántas consultas cambian realmente con E9, cuándo se inhibe por hit de
   librería y si los candidatos que modifica aparecen entre los primeros puestos.
   Igual puntaje redondeado no prueba igual salida.
2. Para cada canal, medir errores que corrige y errores que introduce sobre E10,
   correlación de residuos, cobertura y efecto por aducto. Separar el efecto del
   ordenamiento del efecto de añadir candidatos.
3. Verificar cobertura de simuladores en corrida completa y presupuesto: una
   carga exitosa sobre dos consultas no garantiza que se puntúen todas dentro
   del límite. GLACIER restringido a `[M+H]+` no aporta evidencia en todos los aductos.
4. Ablaciones de una variable: compuerta por confianza de librería, peso de
   simuladores por aducto, fusión de rangos frente a scores calibrados y
   popularidad retirada/atenuada. Ningún cambio se elige por un título con mejor LB.

**Señal para continuar:** ganancia neta en consultas ambiguas del control, sin
perder los aciertos fáciles ni reducir la retención. Si una señal solo mejora
la métrica de fragmentación o la AP de motivos, todavía no pasó esta puerta.

## R3. Tres experimentos con mejor respaldo propio

Usar IDs `R3-*` para no confundirlos con E10/E11 del backlog histórico de 4-oct.
Ejecutar uno por vez, después de R1, con protocolo y presupuesto fijados antes.

| Prioridad | Experimento mínimo | Hipótesis y comparación | Presupuesto inicial propuesto |
|---|---|---|---|
| A | R3-NL: recuperar análogos con m/z + pérdidas neutras y añadir sus señales al ranker existente | E6/E8 sugieren señal; comparar contra m/z usando mismo pool final, modelos y consultas; medir correcciones únicas frente a V29 | 10–30 min CPU para piloto con biblioteca reducida; luego medir escalabilidad en Kaggle |
| B | R3-ISO: reordenador dentro de fórmula con rasgos de fragmentación, similitudes simuladas y motivos probabilísticos | Aprender cuándo creer cada canal; negativos duros tomados de errores reales del control, features fuera de fold | 20–40 min de Kaggle para piloto de ranker; usar predicciones ya calculadas |
| C | R3-SITE: consistencia de picos desplazados/no desplazados con el cambio entre candidato y análogo | Extender E4b sin análogo ni fórmula oracle; comparar señal real, permutada y apagada; medir cobertura global | 15–30 min CPU a un hilo para muestra acotada |

En familias/motivos, usar distribuciones: una molécula puede tener varios motivos
y una familia incierta. Antes de podar, medir cuánto recall se pierde; preferir
reordenamiento suave. En R3-SITE incluir ciclos, simetrías y casos sin picos
informativos; no seleccionar retrospectivamente solo los pares fáciles.

**Aceptación propuesta, a fijar antes de mirar resultados:** mejora pareada
positiva de MRR del sistema completo en el panel de confirmación, intervalo del
95 % que no incluya cero o réplica independiente concordante, y dirección positiva
en al menos dos fuentes adicionales con cobertura suficiente. Proteger C1 con
un margen de no inferioridad predefinido; 0.005 MRR puede servir como objetivo de
ingeniería, no como constante estadística universal. Si hay pocos casos,
ampliar evidencia; no declarar victoria por falta de potencia para detectar daño.

Reportar también todas las consultas, no solo las cubiertas. Hacer pocas
comparaciones predefinidas y reservar confirmación para limitar selección múltiple.

## R4. Adaptación de modelo, solo si hay señal incremental

**Estimación exploratoria: piloto de 20–40 min de Kaggle; ampliación de 2–6 h solo
con mejora validada. Una adaptación completa puede requerir varios días.**

- Primera opción: ajuste contrastivo de un modelo elegible con candidatos de
  igual fórmula y errores del control, entrenamiento por folds y selección en
  fuente distinta. La literatura GLACIER inspira el objetivo; sus ganancias en
  NIST no son resultados transferibles a CASMI. No usar datos, pesos, destilaciones
  ni bibliotecas simuladas derivados de NIST.
- Modelo de familias: tarea auxiliar multietiqueta que mejore el ranking
  condicional. Clustering/autosupervisión solo si beneficia fuentes retenidas;
  controlar que no agrupe únicamente por masa, instrumento o fuente.
- Energía: alinear espectros de la misma molécula, aducto e instrumento, modelar
  presencia relativa de fragmentos y pérdidas en varias energías. Comparar
  agregación sin orden, orden real y orden permutado. E3 obliga a demostrar
  mejora nueva; un pico intenso no identifica por sí solo un enlace fuerte ni
  una posición espacial. La competencia evalúa conectividad 2D.

No arrancar un generador grande o un modelo pico–átomo costoso antes de confirmar
que la señal supera al ensemble existente en R1–R3 y cabe en el presupuesto.

## R5. Generación con compuerta y selección de solución

E7 bajó de 0.230 a 0.227. Proteger los primeros cinco puestos no garantizó mejora.
E8 demuestra una vía de generación de alcance limitado, no una mejora de V29.

Tras validar R3, medir la ganancia de incorporar candidatos generados y el daño
al desplazar candidatos existentes. Calibrar la compuerta con espectros y scores
fuera de fold; nunca con IDs, etiquetas ocultas o un patrón del test visible.
Comparar lista base, generador solo y combinación con igual tope de 25 claves
únicas. Exigir ganancia de MRR global y calibración en mezclas de C2/C3, no solo
éxitos anecdóticos o porcentaje condicionado a encontrar un análogo.

Al seleccionar solución: preferir una mejora pequeña que resiste cambios de
fuente, aducto y semilla a un gran salto en un panel reutilizado. Dos modelos se
combinan solo si sus errores son complementarios y la fusión funciona fuera de
muestra. El público sirve como confirmación escasa, no como conjunto de ajuste.

## Uso del código y de la discusión pública

| Fuente | Uso recomendado y límite |
|---|---|
| [V29](https://www.kaggle.com/code/wangpenghua/casmi26-v29-fusion-pop-glmh) | Control propio E10 medido en 0.397. El 0.415 histórico y los priors privados mencionados por el autor no están reproducidos. Conservar parche de compatibilidad Python/RDKit |
| [Gengsr 0.413](https://www.kaggle.com/code/gengsr/casmi26-fusion-glacier-mh-lb-0-413) | Fuente de ablaciones: compuertas de librería, popularidad y fragmentación relativa. Score del título no verificado por nosotros |
| [V4n/PubChem 0.420](https://www.kaggle.com/code/huseyinemreaksoy/casmi26-v4n-fusion-pubchem-on-public-0-420) | Código descargado al cierre, sin ejecutarlo. Evaluar inserción PubChem, PC_JOIN_N=50, PC_JOIN_MAX_LIB=0.7 y compuertas como cambios separados; falta auditoría completa de dependencias/pesos |
| [B416](https://www.kaggle.com/code/lszlst/casmi26-b416) | Auditoría histórica detectó incompatibilidad de wheels y rutas de fallback; no asumir reproducibilidad por cargar datasets |
| [V44](https://www.kaggle.com/code/imranarif536/casmi26-v44-pairtail-locked-top1) | Excluido como base: 400 predicciones fijas por ID reemplazan top-1. No afirmamos que sean etiquetas verdaderas; retirar el bloque cambia el método y su score no se hereda |
| [Discusión de isómeros/fragmentación](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/743254) | Evidencia ajena resumida en FORUM.md, no medición propia; el corte de discusión es 4-oct. La revisión web de cierre no recuperó su texto actualizado |

La lista actual de notebooks, fuentes descargadas y hashes están en
`research/closeout_20261005/`. Su orden en la API no acredita un score ni un
ranking de medallas. La búsqueda simple sin IDs literales tampoco equivale a una
auditoría de todos los datos y dependencias. Releer reglas y procedencia antes
de adoptar un activo nuevo; mantener registro de licencia/versionado.

## Orden al reanudar y convivencia con RSNA

1. Leer estado de E11 y este cierre; no ejecutar coordinadores históricos.
2. Congelar control, identidad de scorer y manifiestos (R0).
3. Construir validación completa y taxonomía de errores (R1).
4. Medir complementariedad y cobertura (R2); elegir A, B o C de R3 con esa evidencia.
5. Escalar únicamente el piloto que pase la puerta; modelo nuevo o generación
   quedan condicionados a resultados de las etapas anteriores.

GPU local reservada para RSNA. CPU local a un hilo y con límites de memoria;
inferencia/entrenamiento GPU en sesiones cortas de Kaggle. Dar ETA antes de cada
ejecución y actualizarla con medidas reales. Un smoke test valida carga; no
gastarlo repetidamente si código y activos no cambiaron. Un envío por hipótesis
congelada, con manifiesto, validación, decisión y límite de tiempo explícitos.

La siguiente entrega útil no es otro número de leaderboard: es una tabla que
muestre **en cuáles moléculas el control falla, qué señal nueva lo corrige y
cuántos aciertos rompe**, obtenida sin información privilegiada de la consulta.
