import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from r38_common import *
r=read(HERE/'RESULTS.json');c=read(HERE/'checks/cpu_audit.json');g=read(HERE/'checks/gpu_audit.json')
assert c['status']=='PASS_CPU_RECALCULATION' and g['status']=='PASS_GPU_REPLAY'
assert c['RESULTS_sha256']==sha(HERE/'RESULTS.json')
decision=dict(status='COMPLETE_AUDITED_METADATA_SENSITIVITY',utc=utc(),next_experiment='R39',
    next_branch=r['next_R39_branch'],results_sha256=sha(HERE/'RESULTS.json'),
    checks={n:sha(HERE/'checks'/n) for n in ('cpu_audit.json','gpu_audit.json')},
    interpretation='Strong paired sensitivity to missing metadata, not proof that metadata explains external-domain failure',
    observed_development=True,adopted_model=False,submission=False,reserves_accessed=False)
save(HERE/'COMPLETED_REVIEW.json',decision)
lines=['R38 — COMPLETO Y REVISADO','',
       '4096 moléculas de desarrollo ya observado; mismos picos, candidatas y pesos.',
       'MRR@25 de la red preentrenada sobre el catálogo público de R35:']
for mode in MODES:
    s=r['reports']['pretrained__'+mode];d=s['delta_primary']['mrr25']
    lines.append(f"{mode}: MRR {s['primary']['mrr25']:.6f}; Top1 {s['primary']['top1']:.4%}; delta {d['delta']:+.6f}; IC95 {d['ci95']}")
lines += ['', 'Conclusión: la red es sensible a la ausencia de energía e instrumento.',
    'Los casos que ya tenían esos datos ausentes conservan exactamente sus logits.',
    'Ocultar datos NO transforma un espectro timsTOF en Orbitrap ni aísla las causas de R37.',
    'No es un puntaje Kaggle ni una confirmación nueva. Sin pesos actualizados ni submission.',
    'Auditoría propia con recálculo separado: 48 archivos fuente, 98304 rankings, 152292 scores,',
    'todos los IC95 y 96 replays de consulta-condición en GPU; diferencia máxima 5.73e-6.',
    'Tiempo científico: 1m53s; inferencia GPU 70.7s, evaluación CPU 38.5s, VRAM máxima 0.158GiB.',
    'Siguiente: R39, continuación limpia vs continuación con dropout de metadatos, presupuesto igual.',
    'La prueba verificará también el daño en entradas completas y el traslado a R10 observado.',
    'Reservas R32/R27fold0/R21/R22 intactas. Ninguna adopción automática por este diagnóstico.']
(HERE/'REVIEWED_RESULTS.txt').write_text('\n'.join(lines)+'\n',encoding='utf8')
state(decision['status'],active_process=False,pid=None,review_completed_utc=utc(),next_experiment='R39')
receipt=read(HERE/'launch_receipt.json');receipt.update(status='COMPLETE_AUDITED',completed_utc=r['utc'],review_completed_utc=utc());save(HERE/'launch_receipt.json',receipt)
with (ROOT/'experiments/STATUS.txt').open('a',encoding='utf8') as f:
    f.write('\n\n'+utc()+' R38 COMPLETE_AUDITED_METADATA_SENSITIVITY: paired 4096 observed development, same spectra/pools/weights. Pretrained open MRR original .337024; hideCE .227392 (delta -.109632 CI[-.116925,-.102579]); hideInstrument .091832; hideBoth .068031 (delta -.268993 CI[-.279654,-.258940]). Original R34/R35 metrics reproduced; unknown-input cases logits unchanged. GPU70.7s, CPUevaluation38.5s, one thread/0.158GiB. Own 48-pin/98304-ranking/152292-score/96-GPU-replay audit PASS. Missing metadata is not physical domain simulation or proof of R37 cause. No new training/submission/reserve access. R39 condition-dropout paired continuation selected by preregistered rule; authorized cycle R30-R39 continues. See R38 REVIEWED_RESULTS/COMPLETED_REVIEW.\n')
log('R38_CLOSED',branch=r['next_R39_branch'])
