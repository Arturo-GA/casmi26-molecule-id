"""Close R37, preserving primary outputs and reporting numerical limitations."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
assert not (HERE/'COMPLETED_REVIEW.json').exists()
result=read(HERE/'RESULTS.json');review=read(HERE/'checks/review.json')
gpu=read(HERE/'checks/gpu_replay.json');inputs=read(HERE/'checks/observed_inputs.json')
selection=read(HERE/'selection/selection.json');current=read(HERE/'state.json')
assert sha(HERE/'RESULTS.json')==current['results_sha256']
assert review['status']=='PASS_ARITHMETIC_WITH_MASS_TIE_LIMIT'
assert gpu['status']=='PASS_EXTERNAL_AND_ORIGINAL_R34_GPU_REPLAY'
assert inputs['status']=='PASS_OBSERVED_INPUTS_AND_FINGERPRINTS'
assert not result['learned_increment_established']
assert all(selection['weights'][a]==0 for a in ('fp','fp_mass16','fp_isomer','acquisition','scratch'))
for audit,script,field in ((review,'review_completed.py','code_sha256'),(gpu,'review_gpu.py','script_sha256'),(inputs,'review_inputs.py','script_sha256')):
    assert audit[field]==sha(HERE/script)
now=utc();status='COMPLETE_AUDITED_NEURAL_INCREMENT_NOT_ESTABLISHED'

lines=[
    'R37 — nuestra red frente a la base publica fuerte: aporte no establecido',
    'Cierre revisado: '+now,
    status,'',
    'DECISION',
    'Conservar la base publica. Ningun brazo neuronal alcanzo la mejora minima',
    'preinscrita en calibracion. No incorporar R34/R36 ni el ajuste de masa a una',
    'submission con esta evidencia. R36 sigue siendo positivo sobre nuestro propio',
    'sistema de desarrollo; ese resultado no se ha trasladado a la base fuerte.',
    '',
    'CONTEXTO DE KAGGLE',
    'Consulta API de solo lectura durante la preparacion: submission57962347',
    'COMPLETE, scorepublico0.479, reproduccion exacta de la base por otro chat.',
    'Submission57965262, ensemblepublico0.480, seguiaPENDING. No se duplico ni',
    'modifico ninguno; R37 no genero notebook, envio o automatizacion.',
    'El0.479 es un scorepublico real de esa reproduccion, no un resultado deR37.',
    '',
    'QUE SE EJECUTO',
    '512moleculas/875espectros de R10:128calibracion y384evaluacion externa ya',
    'observada, disjuntos por esqueleto. No se abrio ninguna reserva nueva.',
    'La base completa ya estaba calculada. Reutilizarla evito repetir3h45.',
    'Pool comun:25finales primero, luego contexto exportado; deduplicado por',
    'identidad de metrica, mediana70candidatas. La cola no es ranking oficial.',
    '32759identidades-candidatas;32582soportadas. Las177restantes conservan su',
    'puesto, al igual que la consulta con library_max>=.90. Sin respuestas insertadas.',
    '',
    'R34pretrained, scratch y adquisicion: checkpoints congelados, sin entrenamiento.',
    '875espectros se procesaron con todos sus picos; logits promediados por consulta.',
    'CEdesconocida se mantuvo desconocida. Instrumentos:871Orbitrap,3TOF,1otro.',
    'Se probaron red, red+masa16 deR36, red limitada a permutas dentro de formula,',
    'masa sola, adquisicion y scratch. FusionRRF, offset3, alpha0/.05/.1/.2/.35/.5.',
    'Peso y ganador escogidos solamente en128; predicciones congeladas antes de',
    'evaluar384. Ganancia minimaMRR.002 y guardas preregistradas deTop1/Recall25.',
    '',
    'CALIBRACION128',
    'BaseMRR.466777. Mejor delta elegible para red+.000512, red+masa+.000965,',
    'redentreisomeros+.000358, scratch+.001346: ninguno alcanza.002.',
    'Por el criterio congelado, todos quedaron conalpha0. No afirmar que cada',
    'peso pequeno empeoro: hubo mejoras diminutas, insuficientes para el gate.',
    'Los pesos mayores perjudicaron las primeras elecciones en calibracion.',
    'Masaalpha.35 fue el ganador global: MRRcal.470803, sin cambiarlo despues.',
    '',
    'EVALUACION384 — DESARROLLO EXTERNO REUTILIZADO',
    'Metodo                         MRR25       Top1      Top3      Recall25',
]
for arm,label in [('base','Base completa'),('fp','Base+red (alpha0)'),('fp_mass16','Base+red+masa (alpha0)'),('fp_isomer','Base+red en isomeros(alpha0)'),('mass','Base+masa(alpha.35)')]:
    m=result['summaries'][arm]['metrics']
    lines.append(f"{label:31s}{m['mrr25']:.6f}   {round(m['top1']*384):3d}/384   {round(m['top3']*384):3d}/384   {round(m['recall25']*384):3d}/384")
lines += [
    '',
    'Masa menosbase: deltaMRR+.006241, IC95por esqueleto[-.000578,+.013513].',
    'Top1:132->134,3correcciones y1dano. Recall25:251->253,4recuperaciones y2perdidas.',
    'No pasa el criterio de mejora estadistica. Ademas tiene la limitacion numerica',
    'de empates detallada abajo, por lo que no se adopta ni se reajusta.',
    '',
    'La respuesta esta en el contexto de279/384casos;105no se pueden recuperar',
    'con ningun reordenador de este pool. De las133fuera25,28estan mas abajo.',
    'En las512: baseMRR.432815,Top1183/512; masaMRR.438502,Top1184/512.',
    'Estos numeros incluyen calibracion y son descriptivos, no confirmacion.',
    '',
    'DIAGNOSTICOS QUE NO SE ELIGIERON PARA ENVIO',
    'Ordenar por nuestra red sola, con los mismos soportes/fallbacks: MRR.081110;',
    'red+masa16 sola.103442; adquisicion.048346; scratch.052312.',
    'Son mucho inferiores a la base. Un componente puede complementar pese a ser',
    'peor solo, pero aqui la prueba de fusion no encontro aporte suficiente.',
    'Control permutado:32consultas en total,28en evaluacion. Al elegiralpha0para',
    'redentreisomeros, ambos rankings quedan iguales; el0del control es vacuo,',
    'no evidencia de insensibilidad espectral ni de correcta discriminacion.',
    'Solo9raros en evaluacion/1en calibracion: no permite conclusiones robustas.',
    '',
    'EXPOSICION Y CAMBIO DE DOMINIO',
    'Cero claves de R10 en las117324identidades permitidas de R32; cero firmas',
    'espectrales exactas contra653940registros permitidos de entrenamiento/desarrollo.',
    '339de512comparten un Murcko exacto con esas identidades;108esqueletos.',
    'Los173sin match no prueban novedad total: la comparacion no armonizo tautomeros',
    'y agrupa aciclicas. La comparacion inicial por scaffold_group numerico no era',
    'comparable con los SMILES deR10; se corrigio con Murcko antes de congelarR37.',
    'R10 excluyo train/Sanpier/MSG, pero no conocemos todo historial de todos los',
    'motores publicos. Su estado originalDEGRADED por candidatas ICE/GL rechazadas',
    'se conserva; no hubo fallos de motores. No se presenta como una base nueva limpia.',
    'R37 difiere de R35/R36 en identidades, instrumento, CE y catalogo. No identifica',
    'por si solo cual causa la caida, ni prueba que la red sea inutil en timsTOF.',
    '',
    'LIMITACION NUMERICA EN EL CONTROL DE MASA',
    'El orden de masa usaba igualdad exacta para empates. Calculando masas en',
    'distinto orden de atomos aparecen diferencias insignificantes entre isomeros.',
    'Auditoria:571grupos en221consultas con dispersion>0 pero<1e-6ppm;',
    'maximo6.43e-10ppm. RRF puede convertir esos residuos en rangos diferentes.',
    'Diagnostico posterior, alpha.35FIJO y sin volver a seleccionar: redondear',
    'ppm a6decimales cambia214ordenes completos, MRR.427735->.429136,Top1sigue134.',
    'Ese resultado corregido NO es un brazo validado/adoptado. La conclusion de',
    'no adoptar las redes permanece: sus pesos se fijaron a0en calibracion.',
    'Una prueba futura de masa debe fijar tolerancia fisica antes de seleccionar',
    'parametros. No presentar la masa como señal capaz de resolver isomeros.',
    '',
    'AUDITORIA Y RECURSOS',
    'Corrida completa04-nov05:05:09->05:05:39UTC (00:05Peru),30segundos.',
    'Inferencia19.66s incluyendo inicializacion GPU, pico0.125GiB; CPU1.',
    'Los5-15min anunciados eran conservadores por el arranque frio del benchmark.',
    'Preparacion/cierre y revisiones requieren tiempo adicional. No hubo entrenamiento.',
    '63pines,196554scores,26112rankings y46intervalos recalculados por segundo codigo.',
    '875espectros reempaquetados independientemente y512fingerprints auditados.',
    'GPU:36espectros externos y18consultas originales R34 reproducidos; error',
    'maximo4.77e-6 en logits. Promedios de todas las512consultas exactos.',
    'Modelos, orden de filas, unidades y preprocesamiento verificados; no atribuir',
    'el resultado negativo a un fallo de carga. Revision propia, no auditor externo.',
    'Incidente tecnico: consola de prepare/smoke fallo tras guardar resultados',
    'por keywordutcduplicado. Corregido antes del freeze; no se repitio GPU ni',
    'preparacion. Evidencia enchecks/logging_incident.json.',
    'ReservasR32/R27fold0/R21/R22 sin abrir. R38no iniciado. VerNEXT_STEPS.txt.',
]
(HERE/'REVIEWED_RESULTS.txt').write_text('\n'.join(lines)+'\n',encoding='utf8')

next_steps='''Tras R37 — siguiente prueba recomendada: localizar la perdida de robustez
No iniciada. Estimacion preliminar1-2h de preparacion/revision y5-20minGPU;
confirmar con benchmark antes de lanzar. CPU1, sin reservas ni submissions.

R37 responde la pregunta de integracion actual: la red congelada no gano suficiente
en calibracion externa para sumarla a la base0.479. No seguir buscando alpha en
las mismas384ni usar el LB para rescatarla. Tampoco atribuir todo a CE sin medirlo.

R38 sugerido: auditoria pareada de metadatos y transferencia, con pesos fijos.
Usar el desarrollo YA OBSERVADO R34/R35, seleccion de un panel por hash registrada
antes de inferencia. Mantener exactamente moleculas, picos, candidatos y pesos.
Brazos: datos originales; energia reportada ocultada con el flag correcto de
desconocida; instrumento ocultado (codigo0); ambos ocultados. No falsificar una
energia de20/40/60eV ni afirmar que cambiar una etiqueta simula otro espectrometro.
Mantener los dos espectros originales y comparar sobre el mismo pool R35 y,
aparte, dentro de formulas como diagnostico. R34pretrained vs scratch/adquisicion
para separar la dependencia del encoder de la de los metadatos.

Esto identifica causalmente sensibilidad a informacion ausente dentro de un
mismo dominio. No convierte los timsTOF en Orbitrap y no prueba transferencia
quimica. Si la caida de CE/instrumento ocultos es grande, el siguiente entrenamiento
puede probar dropout de condiciones y consistencia multivista con la misma tarea
estructural y negativos de igual formula. Si es pequena, priorizar diversidad
estructural/espectral de train, medida sobre holdouts por identidad/esqueleto,
en vez de asumir que la mascara de energia resolvera R37.

Antes de entrenar, contar cuantas vistas de fit existen por instrumento/CE
conocida/desconocida y por familias de elementos. Mantener fuentes externas
auditadas fuera de cualquier reserva; noNIST. Preinscribir controles de adquisicion,
scratch y cambios del mismo presupuesto de entrenamiento. El modelo de isomeros
debe demostrar una ganancia dentro de formula, no solo eliminar otras formulas.

La validacion incremental timsTOF contra la base publica sigue pendiente.
Los pesos publicos full1/LightGBM estan expuestos a train: cambiar dos checkpoints
y ocultar biblioteca no crea un holdout totalmente nuevo. Explicitar esa matriz,
smoke pequeno, y detener un panel saturado antes de gastar horasGPU.
Reconciliar tambien la submission0.480 del otro chat antes de cualquier nuevo
trabajo de Kaggle. No repetir las12consultas saturadas de R29.

Infraestructura: el control de masa por rango debe tratar diferencias por debajo
de la precision numerica como empates, con regla congelada antes de evaluar.
R37 conserva el original y el diagnostico posterior; no se adopto un peso corregido.
Los scores continuos de red+masa y los controles por rango no tienen la misma
sensibilidad a redondeos; verificar cada mecanismo por separado.
'''
(HERE/'NEXT_STEPS.txt').write_text(next_steps,encoding='utf8')

decision=dict(status='KEEP_PUBLIC_BASE_UNCHANGED',utc=now,reason='Neural arms below minimum calibration gain; selected mass control not statistically established and has numerical tie limitation',
    selected_neural_weights={a:selection['weights'][a] for a in ('fp','fp_mass16','fp_isomer','acquisition','scratch')},
    component_adopted=False,mass_adopted=False,submission=False,public_test_score_of_R37=None,
    raw_result_sha256=sha(HERE/'RESULTS.json'),recommended_next='paired missing-metadata robustness diagnostic; not launched')
save(HERE/'DECISION.json',decision)
current.update(stage=status,active_process=False,reviewed_utc=now,updated_utc=now,decision='KEEP_PUBLIC_BASE_UNCHANGED',
    mass_control_numeric_tie_limit=True,audit_sha256=sha(HERE/'checks/review.json'))
save(HERE/'state.json',current)
receipt=read(HERE/'launch_receipt.json')
receipt.update(status=status,active_process=False,worker_pid=current['pid'],started_utc=current['started_utc'],
               completed_utc=current['completed_utc'],reviewed_utc=now)
save(HERE/'launch_receipt.json',receipt)
completion=dict(status=status,utc=now,active_process=False,submission=False,next_experiment_launched=False,
    result_sha256=sha(HERE/'RESULTS.json'),reviewed_results_sha256=sha(HERE/'REVIEWED_RESULTS.txt'),
    next_steps_sha256=sha(HERE/'NEXT_STEPS.txt'),decision_sha256=sha(HERE/'DECISION.json'),
    checks={p.name:sha(p) for p in [HERE/'checks/review.json',HERE/'checks/gpu_replay.json',HERE/'checks/observed_inputs.json']},
    own_independent_review=True,external_review=False,source_baseline_limit='R10 DEGRADED, candidate support not engine failures',
    numerical_limit='mass-only RRF exact ties, not adopted',reserves_access=False)
save(HERE/'COMPLETED_REVIEW.json',completion)
note=('\n\n'+now+' R37 COMPLETE_AUDITED_NEURAL_INCREMENT_NOT_ESTABLISHED: cached fullpublic0.479 R10,512external/875spectra;128cal/384observedeval scaffold-disjoint. '
      'Same expanded pool median70metricidentities (25finals preserved),177unsupported identity-pairs fixed,1libraryprotectedquery. '
      'R34three frozen checkpoints,all spectra averaged,unknownCE keptunknown. Actualscientificrun05:05:09-05:05:39UTC,30s;GPUinfer19.66s,0.125GiB,CPU1,nonewtraining. '
      'All neural fusion weights selected0 (calgains belowpreinscribed.002). Massalpha.35 selected; evalbaseMRR.421494/Top1 132/384/R25 251, mass.427735/134/253; '
      'deltaMRR+.006241CI[-.000578,+.013513],NOTestablished. No adoption/submission. SoloFPdiagnosticMRR.081110; domain/novelidentity causes notisolated. '
      'Zeroowntrainingkey/exactspectraloverlap;339/512rawMurcko scaffoldseen (notallnewscaffolds). '
      'Ownaudit63pins/196554scores/26112rankings/46CIs/875rawspectra/512FPs/36external+18originalR34GPUreplaysPASS; '
      'mass-only exactties numericallyfragile:571groups221queries,rounding diagnosticfixedalpha changes214orders butTop1still134. Rawresults preserved,controlnotadopted. '
      'LiveKaggleread duringprep:57962347COMPLETE0.479,57965262PENDING;otherchatworkuntouched. R37noKaggleaction. '
      'R32/R27fold0/R21R22reservesunopened. RecommendedR38pairedCE/instrumentmissing audit beforetargetedaugmentationtraining;R38notlaunched. '
      'See experiments/r37_strong_base_transfer/REVIEWED_RESULTS.txt,NEXT_STEPS.txt,DECISION.json,COMPLETED_REVIEW.json.\n')
for path in (ROOT/'experiments/STATUS.txt',ROOT/'CLAUDE.md'):
    with path.open('a',encoding='utf8') as f:f.write(note)
print(json.dumps(completion,indent=2))
