"""Archive audited pilot results and update the existing project log once."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from utils import *

def main():
    assert not (HERE/'closeout_manifest.json').exists()
    result=read(HERE/'results/evaluation.json');numeric=read(HERE/'checks/numerical_audit.json');audit=read(HERE/'checks/result_audit.json')
    assert numeric['status']=='PASS_CPU_REPLAY' and audit['status']=='PASS_RESULT_AUDIT'
    run=read(HERE/'run_state.json');assert run['status']=='COMPLETE_PENDING_AUDIT'
    training=read(HERE/'training_result.json');passed=result['status']=='PROMISING_COMPONENT_PILOT'
    status='COMPLETE_AUDITED_PROMISING_COMPONENT' if passed else 'COMPLETE_AUDITED_NOT_ADOPTED'
    names={'linear_ensemble':'Proyeccion lineal','descriptors_ensemble':'Espectro + descriptores','graph_ensemble':'Espectro + grafo','graph_aug_ensemble':'Espectro + grafo + augmentation','r28_ensemble':'R28 congelado','graph_aug_ensemble_swapped':'Grafo + augmentation, espectro de otro isomero'}
    lines=['R31 — Piloto de espectro completo y estructura molecular',utc(),'',
        'DECISION: '+result['status'],
        'Augmentation supera al mismo grafo sin augmentation: '+str(result['augmentation_established']),
        '', 'DATOS Y ALCANCE',
        '9974 consultas fit:1782 con isomero cercano real y8192 generales de igual formula.',
        '141validacion interna/63esqueletos;128evaluacion/62esqueletos. Esqueletos disjuntos.',
        'Solo folds2–4; ningun esqueleto de evaluacion visto en fit/validacion deR27/R28.',
        '30971estructuras,7754421picos. Todos los picos positivos finitos, sin top-k.',
        'Aducto[M+H]+,timsTOF,20/40/60eV. Neutras3–60atomos; sinP/B/Si/Se/I en este dominio.',
        'La estructura verdadera forma parte de los candidatos por construccion.',
        'Esto NO mide recuperacion abierta, generacion, base0,479, leaderboard ni medalla.',
        '', 'ENTRENAMIENTO',
        '12modelos desde cero:4brazosx3semillas. AdamW,CEcontrastiva+objetivo auxiliar de huella.',
        'Seleccion de checkpoints solo por141validacion; evaluacion abierta tras congelar predicciones.',
        'Augmentation calibrada en830condiciones/283identidades fit:2ppm,log-intensidad0,3,dropdebil0,05.',
        'Registros repetidos no prueban adquisiciones independientes; no datos sinteticos de nuevas estructuras.',
        f"Tiempo entrenamiento:{training['seconds']:.2f}s;pipeline:{run['seconds']:.2f}s;GPUmax:{training['peak_gpu_gib']:.3f}GiB.",
        'CPU1hilo,GPUlocal5070Ti. SinKaggle,submission,datos/pesosNIST ni cambiosRSNA.',
        '', 'EVALUACION128 — promedios de3semillas',
        'Metodo | MRR esperado | Top1 esperado | Top1 con desempate fijo']
    for key,title in names.items():
        m=result['metrics'][key];lines.append(f"{title} | {m['mrr']:.6f} | {m['top1_expected']:.3f}/128 | {m['top1_deterministic']}/128")
    lines += [f"Azar dentro de cada lista:MRR={result['random_mrr']:.6f};Top1={result['random_top1']:.6f}.",
        'Los empates reparten el acierto y promedian posiciones; no se cuentan siempre como errores.',
        '', 'CONTRASTES PAREADOS:grafo+augmentation frente a rival,IC95por62esqueletos']
    for key,c in result['contrasts'].items():lines.append(f"{names.get(key,key)}:deltaMRR={c['delta_mrr']:+.6f},IC95={c['ci95']};corregidos={c['corrected_deterministic']},danados={c['damaged_deterministic']}.")
    lines += ['', 'DIAGNOSTICO DE APRENDIZAJE',
        'En256consultas dificiles fit,promedio3semillas:grafo127aciertos,grafo+augmentation125,33.',
        'El problema aparece tambien en entrenamiento;no atribuirlo solo a generalizacion.',
        'Precision en fit:grafo31011,BF16borra48/256margenes y cambia35argmax.',
        'El error mediano de precision(.002535)supera el efecto de intercambiar espectros(.001034).',
        'Esto identifica una limitacion numerica,no demuestra causa unica delresultado.',
        'ControlR31B:FP32ycurriculo de pares conambasestructuras como positivos;solo fit/val.',
        'No volver a usar las128respuestas para seleccionar modelos. Ver diagnosticos JSON.',
        '', 'LIMITES',
        '128consultas es un piloto; evaluacion interna nueva para esta ejecucion, no una prueba universal de novedad.',
        'R28 tiene distinto entrenamiento:referencia comparativa, no ablation causal de la arquitectura.',
        'La ausencia de cinco elementos raros impide medir generalizacion a ellos.',
        'Atencion del modelo no identifica automaticamente un mecanismo quimico real.',
        'No ajustar ahora hiperparametros sobre estas128respuestas y llamarlas confirmacion nueva.',
        'R27fold0 y reservasR21/R22 siguen sin abrir.',
        '', 'AUDITORIA',
        f"{audit['pins']}pines,{audit['query_method_metrics']}metricas porconsulta/metodo,{audit['bootstrap_contrasts']}contrastesbootstrap reproducidos.",
        f"CPU independiente:{numeric['new_model_scores']}scores nuevos,maxerror{numeric['new_model_max_error']:.3g};R28:{numeric['r28_scores']},maxerror{numeric['r28_max_error']:.3g}.",
        'Datos:24espectros crudos/64grafosreconstruidos,particiones por esqueleto y sin consultas completas identicas entre splits.',
        'Preflight:orden de atomos/picos/candidatas,CPU/GPU,reload,gradientes/aprendizaje y mayor longitud.',
        'Intentos de smoke previos archivados:40pasos lineales insuficientes para umbral;FP16overflowdetectado.',
        'Corregido antes del entrenamiento principal:100pasos de smoke yBF16train/FP32validacion-inferencia.',
        'Ningun entrenamiento principal repetido por error; se conserva todo el historial de semillas.', '']
    (HERE/'RESULTS.txt').write_text('\n'.join(lines),encoding='utf-8')
    now=utc();entry=f"\n\n{now} R31 {status}:12fromscratchmodels/9974fit(1782close+8192general),141val/128evaluation,62evaluation scaffoldsdisjointandnotseenR28. Full7.754Mpeaks,3CE,H+,Enveda. Training{training['seconds']:.1f}s,GPU{training['peak_gpu_gib']:.3f}GiB,CPU1. EvalMRRgraphaug{result['metrics']['graph_aug_ensemble']['mrr']:.6f},graph{result['metrics']['graph_ensemble']['mrr']:.6f},descriptors{result['metrics']['descriptors_ensemble']['mrr']:.6f},linear{result['metrics']['linear_ensemble']['mrr']:.6f},R28{result['metrics']['r28_ensemble']['mrr']:.6f};augmentationEstablished={result['augmentation_established']}. Gates={result['status']}. Fixed closedcandidate pilot,notfullbase/LB/generation;0P/B/Si/Se/I. Numerical+ranking+bootstrap auditsPASS. NoKaggle/submission;R27fold0/R21R22unopened. Noactiveprocess;seeR31/RESULTS.txt.\n"
    for p in [ROOT/'experiments/STATUS.txt',ROOT/'CLAUDE.md']:
        with p.open('a',encoding='utf-8') as f:f.write(entry)
    for filename in ['state.json','run_state.json']:
        s=read(HERE/filename);s.update(status=status,closed_utc=now,active_process=False,audit_status='PASS',result=result['status']);save(HERE/filename,s)
    files=['RESULTS.txt','PROTOCOL.txt','DESIGN.txt','survey.json','prepared_manifest.json','augmentation.json','selection_freeze.json','training_freeze.json',
           'run_freeze.json','prediction_freeze.json','evaluation_open_receipt.json','training_result.json','results/evaluation.json','results/per_query.json',
           'checks/input_audit.json','checks/preflight.json','checks/numerical_audit.json','checks/result_audit.json','state.json','run_state.json','finalize.py','audit_numeric.py','audit_results.py',
           'results/fitting_diagnostic.json','results/precision_diagnostic.json','diagnose_fit.py','diagnose_precision.py']
    save(HERE/'closeout_manifest.json',dict(status=status,utc=now,files={n:sha(HERE/n) for n in files},confirmation_reserved_read=False,submission=False))
    print(json.dumps(dict(status=status,results_path=str(HERE/'RESULTS.txt')),indent=2),flush=True)

if __name__=='__main__':main()
