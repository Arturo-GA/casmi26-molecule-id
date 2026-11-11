"""Run only after reviewing both result audits. Closes, never launches R40."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from r39_common import *

def main():
    r=read(HERE/'RESULTS.json');own=read(HERE/'evaluation/development_results.json');external=read(HERE/'evaluation/external_results.json')
    cpu=read(HERE/'checks/completed_cpu_audit.json');gpu=read(HERE/'checks/completed_gpu_audit.json');training=read(HERE/'TRAINING_COMPLETE.json')
    diagnostic=read(HERE/'evaluation/posthoc_solo_transfer.json')
    assert cpu['status']=='PASS_CPU_AUDIT' and gpu['status']=='PASS_GPU_REPLAY_AND_MEAN'
    assert cpu['results_sha256']==sha(HERE/'RESULTS.json')
    for name,h in read(HERE/'RUN_FREEZE.json')['files'].items():assert sha(ROOT/name)==h,name
    component=own['status']=='POSITIVE_ROBUSTNESS_COMPONENT';transfer=external['status']=='EXPLORATORY_INCREMENT'
    decision=dict(status='COMPLETE_AUDITED',utc=utc(),component_robustness_pass=component,external_exploratory_increment=transfer,
        public_model_adopted=False,reason='Observed development only; no fresh confirmation or submission in this cycle',
        next_step='Fresh locked domain validation before promotion; do not automatically launch R40',
        confirmation_access=False,submission=False,cycle_closed='R30-R39')
    save(HERE/'DECISION.json',decision)
    review=dict(status='COMPLETE_AUDITED',utc=utc(),results_sha256=sha(HERE/'RESULTS.json'),
        training_complete_sha256=sha(HERE/'TRAINING_COMPLETE.json'),decision_sha256=sha(HERE/'DECISION.json'),
        checks={p:sha(HERE/'checks'/p) for p in ('completed_cpu_audit.json','completed_gpu_audit.json')},
        selected_checkpoint_hashes=training['selected_checkpoint_hashes'],independent_external_reviewer=False,
        posthoc_solo_transfer_sha256=sha(HERE/'evaluation/posthoc_solo_transfer.json'),
        cycle='R30-R39',next_experiment_launched=False)
    save(HERE/'COMPLETED_REVIEW.json',review)
    lines=['R39 — entrenamiento pareado completo y revisado',utc(),'','PREGUNTA Y EJECUCIÓN',
        '¿Se puede reducir la dependencia de datos de energía e instrumento sin dañar los casos completos?',
        'Dos copias idénticas de R34, ajustadas en 32768 identidades fit y 23933 esqueletos.',
        'Mismos pares reales, negativos y objetivos; 2 épocas, 4169 pasos y 131072 vistas por brazo.',
        'Una continúa con datos completos; otra recibe, con igual probabilidad, las cuatro condiciones de presencia de metadatos.',
        'No se inventaron espectros, fórmulas ni etiquetas de energía. Se entrenó toda la red espectral y cabezas estructurales.',
        f"Tiempo de entrenamiento y selección interna: {training['seconds']/60:.2f} minutos; pico GPU {training['peak_gpu_gib']:.3f}GiB; CPU1.",
        'Épocas elegidas únicamente con el interno observado de 1024 identidades: '+str({a:v['epoch'] for a,v in training['selection'].items()}),
        '', 'DESARROLLO OBSERVADO — 4096 consultas, candidatos públicos, ventana20ppm',
        'MRR pondera la posición de la respuesta; Top1 reparte los empates. Estos valores NO son puntajes Kaggle.',
        'Original conserva los metadatos disponibles:3755 consultas tienen alguna CE conocida y4081 algún instrumento conocido.',
        'No todas las consultas originales tienen ambos campos completos. Las ausencias previas se conservan.',
        'Método / condición | MRR@25 | Top1 | Top3 | Recall@25']
    initial=read(R38/'RESULTS.json')['reports']
    for mode in MODES:
        s=initial['pretrained__'+mode]['primary'];lines.append(f"R34 inicial / {mode} | {s['mrr25']:.6f} | {s['top1']:.4%} | {s['top3']:.4%} | {s['recall25']:.4%}")
        for arm in ARMS:
            s=own['reports'][arm+'__'+mode]['primary'];lines.append(f"{arm} / {mode} | {s['mrr25']:.6f} | {s['top1']:.4%} | {s['top3']:.4%} | {s['recall25']:.4%}")
    lines += ['',f"Contraste principal dropout frente a continuación limpia sin ambos metadatos: {own['primary_gain']}",
        'Protección de entradas originales (margen predefinido1 punto porcentual enMRR/Top1): '+str(own['clean_guards']),
        'Pasar ese margen NO significa ausencia de daño. Dropout frente a continuación limpia en original: '+str(own['reports']['condition_dropout__original']['versus_clean_continue']),
        'Decisión preinscrita de robustez: '+own['status'],
        '', 'TRANSFERENCIA A BASE FUERTE — 384 moléculas R10 previamente observadas',
        'Mismos pools R37, slots protegidos y pesoRRF fijo0.10, sin elegir nuevos pesos con respuestas.',
        'La columna base es el desempeño local del código de referencia pública0.479, no su puntaje LB.',
        'Con alfa0.10, los dos primeros posiciones con soporte del modelo quedan fijos por álgebra deRRF: Top1 es invariante por diseño.',
        'Este brazo mide cambios en el resto del orden. La red sola se informa por separado en external_results.json.',
        'Método | MRR@25 | Top1 | Top3 | Recall@25']
    for a in ('base','initial',*ARMS):
        s=external['reports'][a]['observed384'];lines.append(f"{a} | {s['mrr25']:.6f} | {s['top1']:.4%} | {s['top3']:.4%} | {s['recall25']:.4%}")
    lines += ['Dropout menos base: '+str(external['reports']['condition_dropout']['versus_base']['mrr25']),
        'Dropout menos R34 al mismo peso: '+str(external['reports']['condition_dropout']['versus_initial_same_alpha']['mrr25']),
        'Decisión de transferencia: '+external['status'],
        'Red sola, diagnóstico descriptivo adicional posterior: '+str({k:diagnostic[k] for k in ('original_R34_solo','clean_continue_solo','condition_dropout_solo')}),
        'Cambio red sola dropout menos red inicial: '+str(diagnostic['versus_original_R34_solo']['mrr25']),
        'Ese contraste posterior no eligió pesos ni modificó predicciones; no es confirmación nueva.',
        '', 'LÍMITES Y CIERRE',
        'Desarrollo reutilizado; no es confirmación independiente. El catálogo propio incluye estructuras verdaderas por procedencia.',
        'Ocultar metadatos conserva la física del espectro y no prueba traslado entre instrumentos.',
        'R10 tiene energía ausente y limitación histórica de candidatas ICE/GL; casi todas las consultas son Orbitrap.',
        'Los raros continúan con soporte insuficiente para afirmar generalización universal.',
        'El experimento no genera moléculas ausentes del catálogo. No demuestra la intuición de un experto ni una medalla.',
        'Auditoría propia: código/entradas congeladas, selección interna recalculada, scores/rankings/IC95 recalculados,',
        'inferencia GPU repetida y medias externas reproducidas. No es una revisión de una persona o agente externo.',
        'Reservas R32/R27fold0/R21/R22 intactas. Sin NIST, nuevos datos, Kaggle, submission o automatización.',
        'No se promovió ningún cambio a la base pública. R30-R39 cerrado; R40 no iniciado.']
    (HERE/'REVIEWED_RESULTS.txt').write_text('\n'.join(lines)+'\n',encoding='utf8')
    cycle_path=ROOT/'experiments/r30s_cycle_20261104.json';cycle=read(cycle_path)
    cycle.update(status='COMPLETE_AUDITED_R30_R39',active_experiment=None,R38='COMPLETE_AUDITED_METADATA_SENSITIVITY',
        R39='COMPLETE_AUDITED; '+own['status']+'; '+external['status'],closed_utc=utc(),updated_utc=utc(),
        completed_experiments=['R'+str(i) for i in range(30,40)],R40_launched=False,
        closure_document='docs/CIERRE_R30_R39_20261104.txt')
    save(cycle_path,cycle)
    state('COMPLETE_AUDITED',active_process=False,pid=None,review_completed_utc=utc(),cycle_closed='R30-R39',
        step=training['steps'],total_steps=training['steps'],epoch=training['identity_epochs'],
        identities_this_epoch=32768,queries_done=4096,arm='all',eta_minutes=0,
        seconds=training['seconds'],training_seconds=training['seconds'])
    receipt=read(HERE/'launch_receipt.json');receipt.update(status='COMPLETE_AUDITED',completed_utc=r['utc'],review_completed_utc=utc());save(HERE/'launch_receipt.json',receipt)
    summary=f"{utc()} R39 COMPLETE_AUDITED: paired 32768fit/2epochs/4169steps/131072views per arm; {training['seconds']/60:.2f}min, GPU{training['peak_gpu_gib']:.3f}GiB, CPU1. Own status {own['status']}, hidden dropout-minus-clean MRR {own['primary_gain']}; clean guards {own['clean_guards']}. External fixedalpha.10 status {external['status']}; dropout-minus-publicbase MRR {external['reports']['condition_dropout']['versus_base']['mrr25']}. No public promotion/submission or sealed access. Cycle R30-R39 COMPLETE; R40 not launched. See R39 REVIEWED_RESULTS/COMPLETED_REVIEW and docs/CIERRE_R30_R39_20261104.txt."
    for path in (ROOT/'experiments/STATUS.txt',ROOT/'CLAUDE.md'):
        with path.open('a',encoding='utf8') as f:f.write('\n\n'+summary+'\n')
    closedoc=['CIERRE DEL CICLO R30–R39',utc(),'','Objetivo de investigación: identificación molecular generalizable y aporte a una base competitiva.',
        'Objetivo deportivo: medalla de plata. Completar este ciclo no significa haber logrado ese objetivo.',
        'R30–R37 estaban concluidos; esta continuación ejecutó y auditó R38 y R39.',
        '', 'QUÉ QUEDÓ DEMOSTRADO Y QUÉ NO',
        'R30: la evidencia de fragmentos de R28 no estableció una mejora sobre la base fuerte en R10.',
        'R31: los pequeños modelos espectro/grafo y augmentation no superaron controles; el piloto usaba listas cerradas y carecía de elementos raros.',
        'R31B: control FP32 y currículo de pares; diagnóstico de aprendizaje, sin nueva evaluación externa.',
        'R32: datos y modelo jerárquico de espectros preparados y auditados; reserva propia de 1024 intacta.',
        'R33: preentrenamiento redujo pérdidas de tareas auxiliares; una lectura lineal congelada no demostró ventaja molecular.',
        'R34: el ajuste supervisado de toda la red sí mostró ventaja frente a la misma arquitectura desde cero en desarrollo observado.',
        '     MRR cerrado con fórmula verdadera: 0.649 frente a 0.508; no equivale a recuperación abierta ni a 0.649 en Kaggle.',
        'R35: con búsqueda pública por masa/aducto, la red preentrenada llegó a MRR 0.337 frente a 0.189 desde cero, en 4096 conocidas en catálogo.',
        'R36: masa de mayor precisión fue la señal útil sobre el componente propio (MRR 0.477). Los conteos predichos no superaron ese control.',
        'R37: esa ventaja propia no se tradujo en una mejora estable sobre la base fuerte 0.479 en el panel externo observado.',
        'R38: con los mismos espectros/pesos/candidatas, ocultar energía bajó MRR 0.337→0.227; ocultar ambos metadatos,→0.068.',
        'R39: '+own['status']+'; transferencia: '+external['status']+'.',
        '', 'LECTURA DEL ÚLTIMO ENTRENAMIENTO',
        f"Sin ambos metadatos: continuación limpia MRR {own['reports']['clean_continue__hide_both']['primary']['mrr25']:.6f}; dropout {own['reports']['condition_dropout__hide_both']['primary']['mrr25']:.6f}.",
        f"Con los datos originales disponibles: continuación limpia MRR {own['reports']['clean_continue__original']['primary']['mrr25']:.6f}; dropout {own['reports']['condition_dropout__original']['primary']['mrr25']:.6f}; inicial 0.337024.",
        'Delta principal e IC95: '+str(own['primary_gain']),
        'Cambio sobre base fuerte local: '+str(external['reports']['condition_dropout']['versus_base']['mrr25']),
        'Hay una pequeña pérdida con metadatos originales frente a continuación limpia; cumple el margen fijado, no es daño cero.',
        'Red sola en R10, diagnóstico posterior: MRR inicial '+str(diagnostic['original_R34_solo']['mrr25'])+'; dropout '+str(diagnostic['condition_dropout_solo']['mrr25'])+'.',
        'Delta e IC95 de ese diagnóstico: '+str(diagnostic['versus_original_R34_solo']['mrr25']),
        'La fusión externa con peso 0.10 conserva por diseño los dos primeros posiciones con soporte del modelo; mide el resto del orden.',
        'No interpretar Top1 invariante como falta de aprendizaje. La red sola también está evaluada en el JSON externo.',
        'Todos los números locales anteriores pertenecen a paneles diferentes; no se ordenan como si fueran el mismo leaderboard.',
        '', 'DÓNDE ESTÁ LA DIFICULTAD',
        '1. Recuperar la identidad: ningún reordenador puede acertar una estructura que no aparece en sus candidatas.',
        '   En 384 R10, la base contiene 251 respuestas en sus 25 y 279 en el contexto ampliado ; 105 siguen fuera.',
        '2. Separar isómeros: conocer masa y fórmula elimina posibilidades, pero no determina conectividad ni posición.',
        '3. Generalizar entre química e instrumentos: ganancias internas amplias pueden desaparecer en otro dominio.',
        '4. Datos escasos: en el fit R34 hay 15 identidades con B, 15 con Si y 2 con Se. Más épocas no reemplazan ejemplos medidos.',
        '5. Validación: los pesos públicos tienen exposición parcial y los paneles propios ya se observaron. Hay que declarar ambas cosas.',
        '', 'SIGUIENTE PROGRAMA PROPUESTO — NO INICIADO',
        'Primero: congelar una única variante candidata y su integración antes de abrir una validación nueva.',
        'Separar timsTOF/Orbitrap, energía presente/ausente, familias, isómeros y estructuras sin referencia;',
        'comparar contra la base completa y contra el mismo entrenamiento sin augmentation. Preparación estimada 1–3 h;',
        'el coste GPU depende del panel y debe medirse antes de lanzar la base completa.',
        'Segundo: si la ventaja de robustez se confirma, ampliar entrenamiento con presupuesto pareado y varias semillas.',
        'Si falla el traslado, investigar dominio/exposición/candidatas antes de aumentar parámetros o prolongar entrenamiento.',
        'En particular, igualar la dificultad y cantidad de isómeros candidatos entre paneles y separar instrumento de novedad química.',
        'La ausencia de energía/instrumento no explica por sí sola el débil resultado externo; R39 recupera el panel propio sin resolver ese salto.',
        'Tercero: ampliar elementos escasos con espectros reales, identidad y condiciones verificadas y licencia compatible.',
        'No usar NIST ni asignar el espectro de una molécula a una modificación química como si fuera una medición verdadera.',
        'Generación de estructuras ausentes y RL requieren objetivos y evaluadores separados; este ciclo no los entrenó.',
        '', 'ARTEFACTOS',
        'experiments/r39_condition_dropout/REVIEWED_RESULTS.txt: resultados y límites del último entrenamiento.',
        'experiments/r39_condition_dropout/models/: dos checkpoints elegidos en interno y estado final recuperable.',
        'experiments/r38_metadata_robustness/REVIEWED_RESULTS.txt: diagnóstico causal de presencia de metadatos.',
        'experiments/r30s_cycle_20261104.json: registro de autorización y cierre.',
        'Las fuentes, código y resultados originales de R30–R38 se conservan. Ninguna submission nueva por esta continuación.']
    (ROOT/'docs/CIERRE_R30_R39_20261104.txt').write_text('\n'.join(closedoc)+'\n',encoding='utf8')
    log('R30_R39_CYCLE_CLOSED',component=component,external=transfer)

if __name__=='__main__':main()
