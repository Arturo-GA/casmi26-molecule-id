"""Summarize audited R34 artifacts without changing the scientific run."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from r34_common import *

assert not (HERE/'COMPLETED_REVIEW.json').exists()
metrics=read(HERE/'checks/completed_metrics_audit.json');replay=read(HERE/'checks/completed_checkpoint_replay.json')
assert metrics['status']=='PASS_R34_COMPLETED_METRIC_AUDIT'
assert replay['status'] in ['PASS_R34_CHECKPOINT_REPLAY','VERIFIED_GPU_REPLAY_WITH_CPU_PORTABILITY_LIMIT']
r=read(HERE/'development_results.json');done=read(HERE/'TRAINING_COMPLETE.json');prep=read(HERE/'prepared.json');freeze=read(HERE/'RUN_FREEZE.json')
for name,h in freeze['files'].items():assert sha(HERE/name)==h,name
for name,h in freeze['source_pins'].items():assert sha(ROOT/name)==h,name
assert r['spectral_signal_gate']=={'pretrained':True,'scratch':True} and r['pretraining_advantage_gate']
now=utc();a=r['summaries'];c=r['comparisons'];props=read(HERE/'evaluation/development/properties.json')
names={'pretrained':'R33 + entrenamiento estructural','scratch':'Misma arquitectura desde cero','acquisition':'Solo condiciones de adquisicion','frequency_prior':'Prior de frecuencias de fit'}
table=[]
for arm,label in names.items():
    s=a[arm];v=s['conditional'];table.append(f"{label:33s} {v['mrr25']:.6f}  {100*v['top1']:6.2f}%  {100*v['top3']:6.2f}%  {s['fp_macro_ap']:.6f}  {s['motif_presence_macro_ap']:.6f}")
elements=[]
for i in [0,5,6,9,11]:elements.append(f"{props['names'][i]:15s} {props['fit_positive'][i]:6d} {props['development_positive'][i]:6d}")
report=f'''R34 — entrenamiento estructural completo: resultado auditado de desarrollo
Revision: {now}
Decision: avance positivo de representacion y ranking cerrado en desarrollo.
Ambos codificadores espectrales superan al control de adquisicion; R33 tambien
supera a la inicializacion desde cero con el MISMO presupuesto supervisado.
No se ha medido todavia un incremento sobre la base comunitaria ni en Kaggle.

Ejecucion terminada el3-nov-2026 a13:38Peru, sin errores. Aproximadamente7h53min
incluyendo inferencia y analisis final; entrenamiento+seleccion interna
{done['elapsed_seconds']/3600:.4f}h.8epocas,54.062pasos conjuntos,
1.704.496presentaciones de espectros por brazo.106.531identidades de fit,
4.096de seleccion interna,4.096de desarrollo externo. No se repitio entrenamiento.
15.545.113parametros activos en cada codificador espectral; control de adquisicion
3.078.121. GPU5070Ti, pico de entrenamiento1.126GiB, CPU un hilo.
Los checkpoints elegidos son epoca8 para ambos espectrales y epoca7 para control.

Evaluacion separada del ajuste supervisado
De4.096identidades,3.556 tienen al menos dos candidatas de igual formula en el
catalogo R32 de117.324estructuras. La formula es verdadera y la respuesta esta
incluida por construccion. Ni formula ni identidad entran al predictor.
Se puntuan candidatas a partir de la huella predicha. Los empates usan su
expectativa (tolerancia1e-6), de modo que los porcentajes no siempre equivalen
a un numero entero de aciertos.

Modelo                             MRR@25     Top1     Top3    AP huella  AP motivos
{chr(10).join(table)}

Top1: la estructura correcta queda primera. Top3: queda entre las tres primeras.
MRR resume su posicion. AP de huella/motivos mide discriminacion de etiquetas;
NO es porcentaje de moleculas correctas ni probabilidad calibrada. Se reportan
{r['fingerprint_bits_reported']}bits y{r['motifs_reported']}motivos con soporte suficiente.

R33 frente a desde cero: Top1 gana
{100*(a['pretrained']['conditional']['top1']-a['scratch']['conditional']['top1']):.2f}puntos porcentuales.
DeltaMRR {c['pretrained_vs_scratch']['mrr_delta']:+.6f}; IC95 descriptivo por
scaffold_group [{c['pretrained_vs_scratch']['ci95'][0]:+.6f}, {c['pretrained_vs_scratch']['ci95'][1]:+.6f}].
R33 frente a adquisicion: deltaMRR {c['pretrained_vs_acquisition']['mrr_delta']:+.6f};
IC95 [{c['pretrained_vs_acquisition']['ci95'][0]:+.6f}, {c['pretrained_vs_acquisition']['ci95'][1]:+.6f}].
El resultado no contradice la sonda R33: aquella solo ajustaba un lector lineal
sobre pesos congelados. Aqui se actualizaron las capas espectrales y las
cabezas con supervision estructural y negativos de igual formula. No es una
ablacion aislada de cada una de esas tareas.

Control de informacion espectral
En342consultas intercambiables por formula y firma de adquisicion, el MRR de R33
cae de{a['pretrained']['permutation']['original_mrr25']:.6f} a
{a['pretrained']['permutation']['swapped_mrr25']:.6f} al intercambiar espectros.
Caida {a['pretrained']['permutation']['delta']:.6f}, IC95
[{a['pretrained']['permutation']['ci95'][0]:.6f}, {a['pretrained']['permutation']['ci95'][1]:.6f}].
El control de adquisicion no cambia. Esto respalda el uso de informacion
espectral adicional a las condiciones de medicion; no demuestra razonamiento
logico, reconstruccion fisica completa ni generacion de moleculas nuevas.

Isomeros cercanos y elementos poco frecuentes
En56consultas con rival de igual formula, esqueleto y Tanimoto>=0,65, R33 acierta
16/56primero y41/56entre los3primeros. Desde cero:10/56 y33/56; adquisicion:
10/56 y26/56. DeltaMRR frente a desde cero {c['pretrained_vs_scratch']['close_delta']:+.6f},
IC95 [{c['pretrained_vs_scratch']['close_ci95'][0]:+.6f}, {c['pretrained_vs_scratch']['close_ci95'][1]:+.6f}].
Es una mejora positiva en un estrato pequeno, no prueba de resolver todos los
isomeros de clase2 de la competencia. Se conserva el panel y su definicion.

El grupo raro NO mejora:67consultas con rivales. Top1 R33
{100*a['pretrained']['rare']['top1']:.2f}%, desde cero
{100*a['scratch']['rare']['top1']:.2f}%, adquisicion
{100*a['acquisition']['rare']['top1']:.2f}%. El Top3 elevado de este grupo se
da tambien en los controles; sus pools tienen otra distribucion y no prueban
robustez rara. Soporte real de algunos elementos en fit y desarrollo completo:
Elemento           Fit    Dev
{chr(10).join(elements)}
Los grupos B/Si/Se son demasiado pequenos para afirmaciones de generalizacion.
No se incorporaron datos ni pesos NIST ni nuevas fuentes externas.

Alcance de la evidencia
Las identidades/esqueletos de desarrollo no se entrenaron en R33 ni R34, pero
este desarrollo ya selecciono el checkpoint auxiliar de R33 y ya se uso en la
sonda. Por tanto es desarrollo observado, NO confirmacion independiente.
R34 escogio sus checkpoints solo en las4.096internas, cuyos espectros R33 si
habia visto sin supervision estructural. Las etiquetas internas no se usaron
en el ajuste supervisado ni como negativos. Se excluyeron todos sus esqueletos.

El presupuesto supervisado fue igual; el coste total no. R33 tuvo ademas4h29min
de preentrenamiento. Una semilla por codificador, sin repeticion estadistica de
entrenamientos. Ambos codificadores eligieron la ultima epoca: no se demuestra
convergencia ni que el brazo desde cero no pueda mejorar con mas presupuesto.
No se comparan estos MRR con0.479publico: son problemas/evaluaciones distintos.
No se conoce recall fuera del filtro de formula ni rendimiento cuando falta la
respuesta en el catalogo. No implica medalla ni resuelve generacion clase3.
Las reservas R32de1024, R27fold0 y R21/R22 permanecen sin abrir.

Verificacion de resultados completada
- {metrics['frozen_hashes']}hashes de codigo/inputs/fuentes y{metrics['prediction_hashes']}de predicciones.
- Seleccion de checkpoints reproducida desde las curvas internas; bitacora
  de{metrics['log_events']}eventos,54.062pasos y1.704.496presentaciones consistente.
-32.768rankings normales/permutados y16.384perdidas recalculados por otra
  implementacion; AP de todas las etiquetas reportables contrastada con sklearn.
-10intervalos por bootstrap de5.000remuestreos reproducidos por pesos de grupos.
- Checkpoints iniciales cotejados con R33 original/preentrenado; cabezas iguales;
  cambios de pesos del codificador y seleccion de epocas verificados.
- {sum(v['gpu_queries'] for v in replay['arms'].values())}consultas reproducidas en GPU,
  {sum(v['cpu_queries'] for v in replay['arms'].values())}en CPU, incluyendo cambio de lotes/padding y pares mas largos.
  Predicciones GPU consistentes con los archivos guardados. Sin actualizar pesos.
- Advertencia numerica CPU: la tolerancia original de logits no pasa en todos
  los brazos (todos pasan: {replay['cpu_logit_tolerance_all_pass']}). No se amplio esa
  tolerancia ni se modificaron predicciones. Consultas CPU con algun cambio
  del orden completo: {sum(v['cpu_numeric_diagnostic']['changed_candidate_order_queries'] for v in replay['arms'].values())}/24.
  El detalle distingue cambios de orden de cambios en el rango de la respuesta.
  En la muestra revisada, el unico cambio de orden pertenece al control desde
  cero (consulta223,195candidatas); la respuesta sigue en rango14. No cambian
  Top1,Top3 niMRR de ninguna de las24consultas CPU comprobadas. El maximo
  desplazamiento de logits del principal es0,00433; diferencia maxima de su
  probabilidad sigmoid0,000283. Son observaciones de la muestra, no una garantia.
  Desactivar la ruta fusionada
  de atencion no elimino la diferencia; su causa exacta no esta establecida.
  No afirmar equivalencia numerica entre dispositivos fuera de la muestra.
  Ver checks/cpu_numeric_diagnostics.json y los intentos originales conservados.
- Primera implementacion del auditor AP resulto lenta por copias de columnas
  de sklearn; se detuvo SOLO ese auditor CPU y se uso la misma metrica binaria
  por columna. Intento conservado; no cambio de experimento ni resultados.
Esto es verificacion reproducible de calculos por este agente, NO una revision
externa independiente. Todos los detalles estan en checks/completed_*json.

Siguiente paso propuesto: R35, medir recuperacion abierta sin formula verdadera
y aporte incremental sobre la base fuerte. No se lanzo otro experimento ni
submission al completar R34. GPU liberada despues de la comprobacion.
'''
(HERE/'RESULTS.txt').write_text(report,encoding='utf-8')
next_steps='''R35 propuesto tras R34 — no lanzado

La representacion supervisada R34 con inicializacion R33 es candidata a continuar.
Los controles descartan que toda la mejora venga de condiciones de adquisicion;
la confirmacion final y la utilidad en la competencia siguen pendientes.

Primero medir recuperacion sin formula verdadera. Fijar catalogo y condiciones
permitidas antes de puntuar: espectro, precursor, aducto y las demas columnas
disponibles al inferir. No filtrar por formula gold ni insertar la estructura
correcta por construccion. Contar respuestas ausentes del catalogo por separado.
Reportar recall@25/@100/@1000, ranking, cobertura por estrato y calibracion de
la abstencion; usar el mismo panel ya observado como desarrollo, no renombrarlo
confirmacion. Congelar el siguiente protocolo antes de ejecutar.

Luego comprobar incremento pareado sobre la base fuerte auditada: misma lista
de candidatas, checkpoint retenido cuando exista, biblioteca enmascarada por
identidad/grupo y exposicion de componentes declarada. Ablaciones obligatorias:
base sola, base+R34, base+control de adquisicion y espectros intercambiados.
Evaluar cobertura y ordenacion por separado. Un modelo aislado con buen MRR
cerrado puede no aportar a una base que ya recoge esa informacion.

Confirmar con semillas adicionales y la reserva R32 solo despues de fijar
arquitectura, pesos, seleccion e integracion. R33 tiene coste extra de
preentrenamiento: si se afirma eficiencia, comparar tambien presupuesto total
equivalente. Continuar la ultima epoca o ampliar datos seria otro experimento,
no una extension silenciosa que reinterprete este panel como confirmacion.

Raros: prioridad pendiente, no exito. Examinar errores por elemento/aducto/fuente
y tamano del pool antes de elegir un especialista. B/Si/Se no tienen soporte
suficiente. Datos externos requieren auditoria de permiso, procedencia, alias,
unidades, instrumentos y exposicion de las reservas. No usar NIST. La generacion
de candidatas ausentes del catalogo sigue siendo una linea distinta.

Antes de portar a CPU u otra GPU, repetir controles numericos y de ranking:
el auditor encontro diferencias CPU/GPU y un cambio de orden de candidatas
en el control desde cero, sin cambiar el rango de la respuesta en la muestra.
La reproduccion en GPU y las metricas originales si se verificaron.

R34 no tiene score Kaggle. No publicar ni hacer una submission que se presente
como mejora sin validacion de formato, reglas y comparacion con la base real.
R35 necesita su preparacion y benchmark antes de comunicar un tiempo de GPU;
el calendario previo de6-10h de trabajo de etapa es orientativo, no una corrida
medida. No se inicio R35, otra repeticion ni una automatizacion durante la revision.
'''
(HERE/'NEXT_STEPS.txt').write_text(next_steps,encoding='utf-8')
review=dict(status='COMPLETE_AUDITED_POSITIVE_DEVELOPMENT',utc=now,results_sha256=sha(HERE/'RESULTS.txt'),next_steps_sha256=sha(HERE/'NEXT_STEPS.txt'),
    source_results_sha256=sha(HERE/'development_results.json'),metric_audit_sha256=sha(HERE/'checks/completed_metrics_audit.json'),
    checkpoint_replay_sha256=sha(HERE/'checks/completed_checkpoint_replay.json'),spectral_signal_gate=r['spectral_signal_gate'],
    pretraining_advantage_gate=r['pretraining_advantage_gate'],external_independent_review=False,
    cpu_logit_tolerance_all_pass=replay['cpu_logit_tolerance_all_pass'],gpu_replay_original_tolerance_pass=True,
    cpu_candidate_order_unchanged=replay['cpu_candidate_order_unchanged'],
    confirmation_access=False,kaggle_submission=False,next_experiment_launched=False)
save(HERE/'COMPLETED_REVIEW.json',review)
state('COMPLETE_AUDITED_POSITIVE_DEVELOPMENT',active_process=False,pid=None,reviewed_utc=now,review_sha256=sha(HERE/'COMPLETED_REVIEW.json'),
    next_experiment_launched=False,confirmation_access=False)
entry=f'''\n\n{now} R34 COMPLETE_AUDITED_POSITIVE_DEVELOPMENT: completed13:38Peru,7h53m including final analysis;8epochs/54062pairedsteps/1704496views perarm. Outer observeddevelopment4096,3556closed true-formula queries: pretrainedMRR.649249/Top1 48.6270%/Top3 77.3771%;scratch.508130/33.4133%/61.5728%;acquisition.322282/16.8497%/38.6257%. PretrainingdeltaMRR+.141118CI[+.130622,+.151588];same supervised budget,extra4h29pretraining,NOT equal totalcompute. Close56Top1 16vs10;deltaMRR+.109710CI[+.041830,+.185185]. Rare67NOgain:Top1 38.6816%vs42.4129%scratch/43.9055%acquisition. Matched342spectral swapsMRR.554517->.113123;acquisitionunchanged. Audit{metrics['frozen_hashes']}frozen/sourcepins/9predictionpins/32768rankings/allAPsklearn/16384losses/10clusterCIs/150GPU+24CPUreplays PASS;own independent calculation,notexternalreview. Initial sources/sharedheads and selectedepochs8/8/7 verified. Development already observed,answer present byconstruction;NOT independentconfirmation,openretrieval,fullbase or Kaggle score. R32confirmation/R27fold0/R21R22 unopened. No active training,submission,externaldata,automation or R35launch. RESULTS.txt/NEXT_STEPS.txt and COMPLETED_REVIEW.json saved in experiments/r34_structural_finetuning.\n'''
entry=entry.replace('150GPU+24CPUreplays PASS','150GPUreplays PASS;24CPUquery metrics unchanged,one control candidate-order change and CPU logit tolerance caveat recorded')
for path in [ROOT/'experiments/STATUS.txt',ROOT/'CLAUDE.md']:
    assert 'R34 COMPLETE_AUDITED_POSITIVE_DEVELOPMENT:' not in path.read_text(encoding='utf-8-sig')
    with path.open('a',encoding='utf-8') as f:f.write(entry)
print(json.dumps(review,indent=2))
