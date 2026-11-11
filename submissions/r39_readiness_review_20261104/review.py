"""Read-only eligibility review of completed R39; does not launch or submit."""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[name]='1'
from pathlib import Path
import json,hashlib,math,collections
from datetime import datetime,timezone
import pyarrow as pa,pyarrow.parquet as pq
pa.set_cpu_count(1);pa.set_io_thread_count(1)
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];R39=ROOT/'experiments/r39_condition_dropout'
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def save(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf8')
stamp=datetime.now(timezone.utc).isoformat()
assert read(R39/'COMPLETED_REVIEW.json')['status']=='COMPLETE_AUDITED'
train=read(R39/'TRAINING_COMPLETE.json')
for arm,digest in train['selected_checkpoint_hashes'].items():assert sha(R39/f'models/{arm}_best.pt')==digest
own=read(R39/'evaluation/development_results.json');external=read(R39/'evaluation/external_results.json')
cols=['molecule_id','instrument_type','adduct','collision_energy_ev','collision_energy_orig_units']
test=pq.read_table(ROOT/'data/test.parquet',columns=cols).to_pydict()
known=lambda v:isinstance(v,list) and bool(v) and all(x is not None and math.isfinite(float(x)) for x in v)
missing_ce=[not known(v) for v in test['collision_energy_ev']]
missing_instrument=[not v or not str(v).strip() for v in test['instrument_type']]
metadata=dict(source='Local downloaded public test.parquet; no target structures or hidden evaluation data read',
    file_sha256=sha(ROOT/'data/test.parquet'),rows=len(test['molecule_id']),molecules=len(set(test['molecule_id'])),
    missing_or_nonfinite_CE_rows=sum(missing_ce),missing_instrument_rows=sum(missing_instrument),
    instrument_counts=dict(collections.Counter(test['instrument_type'])),
    energy_counts=dict(collections.Counter(json.dumps(v) for v in test['collision_energy_ev'])),
    ID_used_only_to_count_queries=True,model_inference_performed=False)
snapshot=dict(recorded_utc=stamp,method='Live authenticated Kaggle CLI competitions submissions queried during this turn, read-only',
    competition='enveda-CASMI26-molecule-id-mass-spectra',
    submissions=[dict(ref=57965262,kernel='jarturo/casmi26-public-base-0480-ensemble',submitted_utc='2026-11-04T00:35:30.160000Z',status='COMPLETE',public_score=.480),
                 dict(ref=57962347,kernel='jarturo/casmi26-public-base-test-context',submitted_utc='2026-11-03T22:57:12.563000Z',status='COMPLETE',public_score=.479)],
    attribution='Existing public notebook reproductions from another coordinated task; neither contains R39 weights',
    new_submission_this_turn=False)
save(HERE/'kaggle_reconciliation.json',snapshot)
report=dict(recorded_utc=stamp,status='DEFER_NEW_SUBMISSION_ON_EVIDENCE',
    user_authorization='Arturo authorizes a Kaggle submission after completing R30-R39 when the trained model is ready and worthwhile.',
    authorization_type='Conditional submission permission persists; no new approval needed when a justified candidate is validated.',
    cycle_complete=True,trained_checkpoints_ready=True,audit_passed=True,Kaggle_R39_bundle_validated=False,
    public_test_metadata=metadata,
    external_R39_fusion_vs_0479=external['reports']['condition_dropout']['versus_base']['mrr25'],
    original_metadata_R39_vs_matched_control=own['reports']['condition_dropout__original']['versus_clean_continue']['mrr25'],
    reasons=['Main R39 benefit is resilience to artificially hidden metadata; this downloaded public test has both fields available in all 1213 rows.',
             'On original inputs dropout loses a small amount versus matched clean continuation; passing the tolerance did not mean zero damage.',
             'Increment above the observed 0.479 reference is inconclusive, and no increment has been validated above our newly confirmed 0.480 reproduction.',
             'Standalone neural transfer also remains inconclusive. Do not promote an internal robustness result as a new leaderboard improvement.'],
    decision='Retain both R39 models, preserve existing scored 0.480 notebook, do not push or submit a new notebook now.',
    next_evidence='Validate a useful incremental signal against the current strong base on a locked suitable panel before packaging a new submission.',
    no_R40_launch=True,no_sealed_reserve_access=True,submission_attempts=0,
    sources={str(p.relative_to(ROOT)):sha(p) for p in (R39/'COMPLETED_REVIEW.json',R39/'evaluation/development_results.json',R39/'evaluation/external_results.json',R39/'evaluation/posthoc_solo_transfer.json')})
save(HERE/'readiness.json',report)
text='\n'.join([
    'Revisión de envío posterior a R30–R39',stamp,'',
    'Autorización de Arturo: enviar a Kaggle cuando el modelo esté listo y el intento valga la pena.',
    'Los experimentos y sus auditorías terminaron. Los pesos existen, pero no hay un paquete R39 validado para Kaggle.',
    '',
    'Decisión actual: conservar R39 como componente de investigación; no realizar una nueva submission.',
    'Su principal beneficio aparece al ocultar energía o instrumento. El test público local contiene400 moléculas y1213 espectros:',
    'los1213 indican timsTOF y tienen valores de energía finitos. No se consultaron estructuras verdaderas.',
    'Con los metadatos originales, dropout pierdeMRR0.006317 frente a la continuación normal (IC95 [-0.009486,-0.003223]).',
    'Su combinación con la base0.479 sumaMRR0.000482 en el panel externo observado, conIC95 [-0.0000045,+0.0011443]: no concluyente.',
    '',
    'Kaggle consultado en vivo: ref57965262 COMPLETE, puntaje público0.480; ref57962347 COMPLETE,0.479.',
    'Son reproducciones de notebooks públicos ya enviadas; el0.480 no es un resultado del modelo R39.',
    'Ningún envío, entrenamiento, experimento R40 ni acceso a reservas nuevas por esta revisión.',
    'La autorización condicional de envío queda registrada; este resultado no justifica gastar otro intento todavía.',
    'Detalle reproducible de metadatos y referencias: readiness.json y kaggle_reconciliation.json.'])
(HERE/'DECISION.txt').write_text(text+'\n',encoding='utf8')
with (ROOT/'experiments/STATUS.txt').open('a',encoding='utf8') as f:
    f.write('\n\n'+stamp+' POST-R30S SUBMISSION READINESS: Arturo conditionally authorizes submitting a ready worthwhile model after cycle completion. R39 trained/audited, but new submission deferred on evidence, not missing permission. Public downloaded test metadata-only check:400 queries/1213spectra, all timsTOF and finite CE; none lacks target metadata. R39 strongest gain was artificial metadata omission, original-input MRR delta vs clean -.006317; external added MRR +.000482 CI crosses0. LIVE Kaggle reconciliation:57965262 COMPLETE0.480;57962347 COMPLETE0.479. These are public reproductions from other coordinated work, NOT R39. No new notebook/submission/training/reserve access. See submissions/r39_readiness_review_20261104/{readiness.json,kaggle_reconciliation.json,DECISION.txt}.\n')
print(json.dumps(dict(status=report['status'],test_metadata=metadata,existing_best_public_score=.480,new_submissions=0),indent=2))
