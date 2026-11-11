"""Persist audited completion without touching frozen experiment artifacts."""
import hashlib,json
from datetime import datetime,timezone
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
e=read(HERE/'evaluation.json');post=read(HERE/'posthoc_analysis.json')
assert read(HERE/'audit.json')['status']=='PASS'
assert read(HERE/'report_qa.json')['status']=='PASS'
assert sha(HERE/'REPORT.html')==read(HERE/'report_build.json')['sha256']
for phase in ('A','B'):assert sha(HERE/f'predictions_{phase}.json')==read(HERE/f'freeze_{phase}.json')['predictions_sha256']
assert read(HERE/'freeze_A.json')['utc']<read(HERE/'freeze_B.json')['utc']<read(HERE/'unblind_event.json')['utc']
assert e['n']==20 and len(e['cases'])==20
assert post['pooled40_descriptive']['A']['correct_top1']==22
assert post['pooled40_descriptive']['B']['correct_top1']==22
assert post['pooled40_descriptive']['chemical_coverage']['correct_top1']==17
now=datetime.now(timezone.utc).isoformat()
lines=['R17: SEGUNDA PRUEBA CIEGA — COMPLETE_AUDITED',now,'',
'20 identidades nuevas / 47 espectros / 313 candidatos. Sin repetir identidades, fórmulas ni esqueletos del reservorio R16 completo.',
'Modelos propios R6+R8+R13 congelados; sin entrenamiento. A fijada antes de ver rankings R13; B fijada antes de abrir respuestas. No búsquedas de identidad.',
'']
for name,m in e['metrics'].items():lines.append(f"{name}: top1 {m['correct_top1']}/20; top3 {m['correct_top3']}/20; MRR@25 {m['mrr25']:.6f}")
lines+=['',
'A frente a cobertura: corrigió B26/B27, ningún acierto dañado. Mecanismos propuestos, no experimentalmente demostrados.',
'B frente a A: corrigió B31/B38; dañó B37. B34 empeoró del puesto3 al7.',
'B21: respuesta ausente del pool por error observado +11.761ppm frente a ventana +/-10ppm. Sí existe en catálogo original. Contada como fallo en todos los denominadores; no se cambió el pool.',
'Confianza A: alta8/8,media2/3,baja0/9. B: alta8/8,media1/3,baja2/9. Confianza cualitativa NO calibrada.',
'40 casos acumulados: A22/40top1 y32/40top3; B22/40top1 y36/40top3; cobertura17/40top1. Cinco correcciones A-cobertura incluyen un desempate arbitrario acertado enR16/B19.',
'No es una mejora medida sobre MIDX0.479 ni un puntaje Kaggle. Muestra elegida por ambigüedad, no estimación de test oculto o medalla.',
'La semilla principal fijada antes obtuvo7/20; otras8/20 y5/20. No seleccionar comparador a posteriori.',
'',
'Auditoría: 5859 comprobaciones de ranking/picos PASS; 24 controles de encoder con deriva0;8192 coincidenciasCPU/GPU. Firmas de predicciones intactas. HTMLdesktop/mobile320px/filtros/43dibujosPASS y visualmente inspeccionado.',
'Recursos: preparaciónCPU1hilo; físicaGPU16.234s + inferencia18.422s; pico0.189GiB. GPUlocal observada0% al terminar. Sin nuevo notebookKaggle,submission,GitHubpush,automatización ni publicación web.',
'R10 separado, no se inspeccionaron sus resultados ni se cambió su ejecución. Sus etiquetas se leyeron automáticamente solo para exclusiones de preparación.',
'Informe local: REPORT.html. Expedientes originales y razones de ambas fases incluidos. Las notas posteriores se distinguen de las decisiones ciegas.',
'',
'Siguiente paso PROPUÉSTO, NO INICIADO: convertir precisión de masa/composición de varios productos y recuperación por calidad en variables reproducibles; desarrollo y evaluación nuevos de >=200moléculas sobre baseline comunitario completo. Los40casos pasan a desarrollo, no nueva confirmación.']
(HERE/'RESULTS.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')
state=dict(status='COMPLETE_AUDITED',utc=now,n=20,report='experiments/r17_blind_replication20/REPORT.html',
    metrics=e['metrics'],comparisons=e['comparisons'],missing_candidate_case='B21',pooled40=post['pooled40_descriptive'],
    models_frozen=True,new_training_runs=0,new_kaggle_runs=0,new_submissions=0,predictions_unchanged=True,
    followup_is_proposal_only=True,other_experiments_untouched=True,
    artifact_hashes={name:sha(HERE/name) for name in ['PROTOCOL.txt','preparation_audit.json','selection_audit.json','predictions_A.json','predictions_B.json','freeze_A.json','freeze_B.json','unblind_event.json','evaluation.json','audit.json','posthoc_analysis.json','REPORT.html','report_qa.json','RESULTS.txt']})
(HERE/'state.json').write_text(json.dumps(state,ensure_ascii=False,indent=2),encoding='utf-8')
status=ROOT/'experiments/STATUS.txt'
entry=(f"\n{now} R17 BLIND REPLICATION20 COMPLETE_AUDITED: explicit user go;20new identities/47spectra/313candidates, excludes entire125queryR16reservoir byidentity/formula/scaffold. A10/20top1,17/20top3,MRR.656798; B11/20top1,17/20top3,MRR.701441. FrozenR13primary7/20,otherseeds8/20and5/20,3seedRRF6/20,untrainedcoverage8/20. A correctedcoverageB26/B27,no damage. B correctedA B31/B38,damagedB37;B34rank3->7. B21truecandidate absent: +11.761ppm exceedsfixed10ppm; existsoriginalcatalogue, retainedfailure,noadjustment. Pooled40:A22top1/32top3,B22/36,coverage17top1;oneof5A-covcorrectionsisR16arbitrarytie. NOT MIDX0.479/hidden-test/medalestimate. 24encoderchecksdrift0,8192CPU/GPU,5859rank/peakchecksPASS;predictionsunchanged. LocalGPUphysical16.234s+inference18.422s,peak.189GiB,CPU1thread;no training/Kaggle/submission/automation/GitHub/sitepublication. REPORT.html contains20casefiles/43structures;desktop/mobile320pxQA PASS. GPUlocal observedidle21:43UTC. R10separate/untouched. Next>=200freshcasesandautomatedfeaturesPROPOSALonly.\n")
existing=status.read_text(encoding='utf-8')
assert 'R17 BLIND REPLICATION20 COMPLETE_AUDITED' not in existing,'Do not append duplicate completion'
with status.open('a',encoding='utf-8') as f:f.write(entry)
print(json.dumps(dict(status=state['status'],utc=now,report=state['report'],all_checks='PASS',frozen_predictions='unchanged')))
