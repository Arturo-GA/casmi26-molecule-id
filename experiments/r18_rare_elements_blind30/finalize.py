from common import *
from datetime import datetime,timezone

e=read(HERE/'evaluation.json');post=read(HERE/'posthoc_analysis.json')
assert read(HERE/'audit.json')['status']=='PASS' and read(HERE/'report_qa.json')['status']=='PASS'
assert sha(HERE/'REPORT.html')==read(HERE/'report_build.json')['sha256']
for phase in ('A','B'):
    assert sha(HERE/f'predictions_{phase}.json')==read(HERE/f'freeze_{phase}.json')['predictions_sha256']
assert read(HERE/'freeze_A.json')['utc']<read(HERE/'freeze_B.json')['utc']<read(HERE/'unblind_event.json')['utc']
stamp=datetime.now(timezone.utc).isoformat()
lines=['R18 — 30 casos de elementos poco representados — COMPLETO Y AUDITADO',stamp,'',
'Revisión solicitada por Arturo antes de entrenar. No se entrenó ningún modelo.',
'Se revisaron 30 identidades, 53 espectros y 285 candidatos. Sin consultar respuestas hasta sellar A y B.',
'29 casos estrictos sin solapamiento de identidad/fórmula/esqueleto con las exclusiones declaradas; 1 Se diagnóstico con esqueleto acíclico compartido, excepción previa.',
'No es reconstrucción de novo, comparación MIDX0.479, estimación Kaggle ni demostración de medalla.','',
'RESULTADOS (primera opción / entre tres / MRR@25)']
for name,m in e['metrics'].items():lines.append(f"{name}: {m['correct_top1']}/30 | {m['correct_top3']}/30 | {m['mrr25']:.6f}")
lines += ['',
'A-cobertura: +2 aciertos (E13 y E25), cero daño. Ambos son siloxanos cíclicos de la misma familia. Prueba pareada descriptiva p=0.5.',
'B-A: cero aciertos corregidos o dañados; tres cambios de primeras opciones de baja confianza. E04 pasó de rango5 a6.',
'Confianza A/B: alta23/23, media2/2, baja1/5. No son probabilidades calibradas.','',
'CONTROL DE SESGO POSTERIOR — CAMBIA LA INTERPRETACIÓN',
'Después de corregir se diseñó un control que conoce la selección del panel: restringe candidatos a cualquiera de P/B/Si/Se/I y elige la mejor cobertura.',
'Ese control obtiene27/30. No es preregistrado ni un modelo general; en test no sabemos que una consulta lleva esos elementos.',
'21/30 casos tienen solo un candidato con cualquiera de esos elementos; 10/30 tienen solo dos candidatos; 23/27 respuestas recuperadas no tienen rival de la misma fórmula.',
'Por ello26/30 no demuestra generalización ni superioridad química sobre el conocimiento del panel. Es un diagnóstico útil, no confirmación de modelo.',
'No acumular porcentajes con R16/R17: distribución y dificultad distintas.','',
'POR ELEMENTO: A / cobertura / R13 principal',
'P:11/11 |11/11 |7/11; I:10/12 |10/12 |6/12; Si:3/4 |1/4 |0/4; B:1/2 |1/2 |0/2; Se:1/1 |1/1 |1/1.',
'Sin Se: A25/29, cobertura23/29, R13principal13/29. Se/B/Si insuficientes para fiabilidad por elemento.','',
'FALLOS',
'E08(yodo): candidata real existe en catálogo grande, pero diferencia+17.932ppm fuera de±10. Precursor328.0 compatible con redondeo.',
'E24(yodo): candidata real existe, diferencia+15.019ppm fuera de±10. Causa del desfase no demostrada.',
'E27(boro): diferencia−18.010500Da, compatible con [M+H−H2O]+ anotado como[M+H]+. Hipótesis posterior, sin cambiar pool ni dar crédito.',
'E04(silicio): candidata presente, pero productos pequeños e inespecíficos. Fallo conservado, abstención registrada antes.','',
'EXPOSICIÓN DE LOS MODELOS',
'R6: cero consultas positivas con P/B/Si/Se/I entre42998. No significa cero exposición del sistema completo.',
'R6 candidatos negativos elegibles únicos: P474/B18/Si19/Se1/I86. No es registro de muestreo efectivo.',
'R13 entrenamiento auxiliar de familias: P51/B5/Si2/Se1/I34 entre9677moléculas.',
'14/30 identidades R18 estaban como candidatos negativos elegibles R6; sus espectros no eran consultas positivas.',
'Novedad y separación se refieren a consultas/identidades supervisadas del protocolo, no ausencia absoluta de estructura en el catálogo.','',
'SIGUIENTES PASOS PROPUESTOS, NO INICIADOS',
'1. Auditar recuperación por precisión de precursor/aducto y detectar posibles pérdidas de agua, con reglas fijadas fuera de estos30casos.',
'2. Automatizar hipótesis de fórmulas de fragmentos, error de masa, conservación elemental y series de fragmentación. El piso actual0.005Da es amplio para picos pequeños.',
'3. Confirmar en>=200consultas nuevas mezclando comunes/raras sin revelar grupo; incluir isómeros y señales de fondo, separar identidad y familia/esqueleto.',
'4. Comparar cada señal y el baseline público completo. Solo después decidir entrenamiento de reordenador o GNN; RL no es la primera inversión respaldada.',
'Los30yaobservados quedan para diagnóstico/desarrollo, no reutilizarlos como confirmación.','',
'RECURSOS Y AUDITORÍA',
'CPU1núcleo/hilo. GPUlocal solo inferencia:15.829s físico+17.875s redes, pico0.1813GiB.',
'24controlesencoderderiva0;8192coincidenciasCPU/GPU;5289comprobacionesrango/pico;53vistasalineadas.',
'Preflight inicial detectó arrays de picos insuficientes; se arregló filtrando todos los elegibles antes de la selección final y antes de GPU.',
'Sin entrenamiento/Kaggle/submission/NIST/GitHub/automatización/publicación. R10 separado, sin consultar resultados.',
'REPORT.html:30expedientes,50estructurasSVG,razonamientos A/B originales,datos completos conservados,diagnóstico y roadmap.',
'QA escritorio1280px y móvil320px:PASS, sin desbordamiento, todos los filtros y navegación correctos.',
'implementation_manifest.json es instantánea inicial de copia de scripts; unblind_event.json fija los hashes reales previos a abrir respuestas.',
'Artefactos posteriores y reportes se identifican como post-hoc; decisiones/protocolo/pools permanecen intactos.']
(HERE/'RESULTS.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')
state=dict(status='COMPLETE_AUDITED_DIAGNOSTIC_ONLY',utc=stamp,experiment='R18',cases=30,training_started=False,
    notebooks_launched=0,submissions=0,local_GPU_inference_complete=True,report='REPORT.html',
    main_result='A26/30 vs coverage24/30; two cyclic siloxane gains; posthoc selection-prior control27/30 invalidates generalization inference from headline accuracy.',
    remaining_work_for_this_request=[],next_step='Proposed only: mixed common/rare blind confirmation, retrieval and fragment-formula diagnostics before training.',
    no_automatic_continuation=True)
save(HERE/'state.json',state)
manifest=dict(utc=stamp,phase='Final post-hoc report and completion',files={str(p.relative_to(HERE)):sha(p) for p in sorted(HERE.iterdir()) if p.is_file() and p.suffix in ('.py','.mjs','.txt','.json','.html','.png') and p.name!='final_artifacts.json'},
    frozen_decisions={p:read(HERE/f'freeze_{p}.json')['predictions_sha256'] for p in ('A','B')})
save(HERE/'final_artifacts.json',manifest)
statuspath=ROOT/'experiments/STATUS.txt'
marker='R18 RARE-ELEMENT BLIND30 COMPLETE_AUDITED_DIAGNOSTIC_ONLY'
if marker not in statuspath.read_text(encoding='utf-8'):
    with statuspath.open('a',encoding='utf-8') as f:
        f.write(f'\n\n{stamp} {marker}:30identities/53spectra/285candidates;29strict+1Se scaffold-relaxed diagnostic preregistered. A26/30top1,26top3,MRR.873333;B26/30,26top3,MRR.872222;R13primary14/30,other17/30and14/30;coverage24/30;RRF16/30. A-cov+2(E13/E25 cyclic siloxanes),no damage;B no gains. CRITICALposthocbiascontrol:restrict to anyP/B/Si/Se/I then coverage27/30;21casesonly1rare candidate,10pools2. Headline26/30NOTgeneralizationproof;do notpoolR16/R17. MissingE08+17.932ppm,E24+15.019ppm,E27-18.010500Da(possibledehydratedion),allcountedfailures;E04presentbutunresolved. R6positive rare0,butR13familytrainP51/B5/Si2/Se1/I34;14R18identitieseligibleR6negativecandidates. FrozenA/B beforeanswers verified;5289rank/peakchecks,24encoderexact,8192CPU/GPU. LocalGPU33.704s,peak.181GiB,CPU1core/thread;no training/Kaggle/submission/NIST/GitHub/automation/sitepublication,R10untouched. REPORT.html30cases50structuresdesktop/mobileQA PASS;seeRESULTS.txt. Nextmixedcommon/rare>=200blindpanelandautomatedsignalsPROPOSALONLY.\n')
print(json.dumps(state,ensure_ascii=False,indent=2))
