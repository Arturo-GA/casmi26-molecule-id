"""Write the R23 closeout from frozen/evaluated artifacts; never alter choices."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'): os.environ[k]='1'
import hashlib, html, json
from datetime import datetime, timezone
from pathlib import Path
from html.parser import HTMLParser
from rdkit import Chem
from rdkit.Chem.Draw import rdMolDraw2D
if os.name=='nt':
    import ctypes
    ctypes.windll.kernel32.GetCurrentProcess.restype=ctypes.c_void_p
    ctypes.windll.kernel32.SetProcessAffinityMask.argtypes=[ctypes.c_void_p,ctypes.c_size_t]
    assert ctypes.windll.kernel32.SetProcessAffinityMask(ctypes.windll.kernel32.GetCurrentProcess(),1)
P=Path(__file__).resolve().parent
def read(name): return json.loads((P/name).read_text(encoding='utf-8'))
def sha(name): return hashlib.sha256((P/name).read_bytes()).hexdigest()
def save(name,data): (P/name).write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
E=read('evaluation.json'); A=read('result_audit.json'); F=read('teacher/final_freeze.json')
assert A['status']=='PASS_INDEPENDENT_POST_UNBLIND_AUDIT'
assert E['baseline']['top1']==98 and E['teacher']['top1']==93 and not E['signal_gate_pass']
for name,digest in F['hashes'].items(): assert sha(name)==digest

RESULTS='''R23 COMPLETO Y AUDITADO: EL MAESTRO NO MEJORA LA BASE EN ESTE PILOTO
2026-11-02 UTC

100 moléculas nuevas para nuestro historial:
                         Base completa      Maestro individual
Primera elección         98/100             93/100
Respuesta entre las 3    100/100            100/100
MRR@25                   0.990000           0.961667
Respuesta en candidatos  100/100            100/100

MRR@25 promedia 1/posición de la respuesta correcta; mayor es mejor.
Delta maestro-base: -0.028333. IC95 bootstrap pareado por identidad
[-0.058333,-0.001667]; por scaffold [-0.058335,-0.001700].
El criterio de promoción prerregistrado NO pasó. Es un piloto pequeño con
sólo siete cambios de primera elección; no prueba que cualquier futuro
maestro sea inútil, ni estima capacidad en el test oculto de Kaggle.

Se revisaron individualmente los100casos y se escribieron elecciones,
evidencia, rivales, contraevidencia e incertidumbre antes de abrir respuestas.
Se conservaron93primeras elecciones y se cambiaron7:1corrección(Z094),
6daños(Z007,Z021,Z025,Z027,Z050,Z098). Z019 siguió incorrecto, con la respuesta
en segunda posición. Hubo78cambios del prefijo de tres, sin mejora del Top3.
Top1/Top3 son elecciones individuales; MRR25 usa prefijo manual y cola
automática congelada. No fue generación de moléculas desde cero.

Lectura posterior de los errores, sin reescribir decisiones originales:
Z007/Z027: un candidato rival con fragmentación sencilla y compatible no
basta para desplazar al conjunto completo de evidencias de la base.
Z021: interpretar una pérdida cercana a NH3 como prueba de amida primaria
promovió una estructura incorrecta. La coincidencia de masa no demuestra
un mecanismo ni un grupo funcional exclusivo.
Z050: formaldehído no discriminó correctamente dos cadenas con alcohol.
Z025/Z098: mejores puntuaciones de componentes individuales no garantizaron
mejorar la combinación final de la base.
Z094: la hipótesis de pérdida combinada H2O+N2 y el acuerdo de motores
originales favorecieron correctamente al tetrazol. Un acierto no valida la regla.
Z019: los principales fragmentos no resolvieron dos isómeros de posición.

Límite decisivo: nuevas para nosotros NO significa nuevas para todos los pesos.
Las100identidades figuraban en los datos usados para reajustar final_model.pt
público. Se retiraron655espectros de esas identidades de ambas bibliotecas,
manteniendo el catálogo íntegro. Eso no borra lo aprendido por los pesos.
El98% describe este panel y NO predice98% en test ni un scoreKaggle de0.99.
No se ha aislado cuánto procede de exposición previa, análogos, catálogo u
otras señales. Complementar modelos entrenados con Enveda es válido; afirmar
generalización a moléculas desconocidas por todos requiere otra evaluación.
En esta comparación incremental sí observamos daño del maestro.

Enveda-180:363espectros,97scaffolds,50nuevos para nuestro historial.
En esos50:base49/50,maestro45/50. En los otros50:base49/50,maestro48/50.
Cero casos de la categoría rara P/B/Si/Se/I usada enR20. No hay conclusión
nueva sobre esos elementos, ni sobre rescatar respuestas ausentes del top25.
Los100tenían la respuesta en el conjunto de candidatos.

Confianza subjetiva, análisis descriptivo posterior, NO calibración:
>=0.70:35/35ambos;[0.50,0.70):49/56maestro vs54/56base;<0.50:9/9ambos.
Los7cambios estaban entre0.57y0.66. El buen resultado de los casos conservados
no demuestra que la confianza detecte cuándo corregir. Z068/Z073/Z082 se
marcaron antes de respuestas por explicación débil y la base acertó los3:
esas alertas tampoco justifican automáticamente excluir datos o cambiar ranking.

Kaggle jarturo/casmi26-r23-blind-teacher-enveda-gpu v1 COMPLETE.
Runtime4309.417s=1h11m49s; estimación original4-8h. Preflight17.556s,
base4260.960s,evidencia30.467s. IntegridadPASS,0errores,0placeholders,
100identidades retiradas de referencias,0prohibidas restantes,catálogos íntegros.
Freeze05:02:19.607UTC; apertura de respuestas05:02:24.792UTC.
Ceguera procedimental, no custodio independiente ni aislamiento criptográfico.
Auditoría independientePASS:218hashes,2600claves métricas,100rankings,
400campos originales de justificación y20000réplicas bootstrap contrastadas.

Decisión: conservar la base. No entrenar un alumno que imite estas elecciones.
El harness quedó completo: paquetes, decisiones, compromiso, evaluación y
100ejemplos con etiquetas verdaderas y errores del maestro preservados en
student/development_examples.json. Son DESARROLLO, no futuro test.
No se entrenó alumno ni se hizo submission,nuevo notebook,publicación o push.
R21/R22 no se alteraron; su estado no se reconfirmó en este cierre.
Ver REPORT.html, evaluation.json, result_audit.json y NEXT_STEPS.txt.
'''

NEXT='''R23 CERRADO. NO RELANZAR NI CAMBIAR DECISIONES CONGELADAS.

Base98->maestro93Top1;100->100Top3;MRR.990000->.961667;1corregido/6dañados.
Criterio de promociónFAIL. Exportación de desarrollo lista, alumno sin entrenar.

Propuesta siguiente, NO INICIADA:
1. Preparar un nuevo panel con procedencia y exposición a pesos auditables.
   Separar un panel aleatorio para rendimiento y uno diagnóstico de desacuerdos.
   No seleccionar sólo casos previamente corregidos ni confundir la precisión
   en casos difíciles seleccionados con la de una muestra representativa.
   Enveda-NP/fuentes externas sólo tras revisar disponibilidad y solapamientos.
2. Contrastar final_model.pt con best_validation_model.pt para identidades de
   su validación original, manteniendo catálogo y referencias idénticos. Esto
   aísla UN componente; no garantiza independencia de los demás pesos públicos.
   Estimar recursos tras confirmar inputs, antes de lanzar cualquier notebook.
3. Validar especificidad de pérdidas frente a isómeros y coherencia de masas,
   energías y polaridades. Diferenciar cobertura de fragmentos comunes de
   señales que realmente discriminan. Z094 es una hipótesis; Z007/Z021/Z027/
   Z050 son contraejemplos obligatorios. Una coincidencia no demuestra mecanismo.
4. Si luego se entrena un alumno: etiquetas verdaderas como objetivo; evidencia
   del maestro como señales auxiliares verificables. Comparar mismas etiquetas,
   arquitectura y presupuesto: sin maestro, con evidencia y evidencia permutada.
   Conservar daños y abstenciones. No destilar decisiones erróneas como verdad.
5. Adoptar sólo tras mejora pareada en un holdout nuevo por identidad y scaffold,
   control de daños y análisis por fuente/isómeros. Los100R23ya son desarrollo.

R23 no sustenta RL de reconstrucción: seleccionó catálogo, no reconstruyó
átomos/enlaces desde cero. El problema demostrado es cuándo corregir sin
estropear una base fuerte. No requiere que alumno/base aprendan familias
totalmente distintas; requiere una evaluación que mida lo que afirmamos.

Sin exploit molecule_id ni datos/pesos NIST. CPUlocal1hilo/core. Ningún nuevo
experimento/submission/publicación/automatización iniciado en este cierre.
R21/R22 es separado: no duplicar ni reiniciar por este documento.
'''

ERRORS={
'Z007':'Daño: la fragmentación más sencilla del rival no garantizó la identidad correcta.',
'Z019':'Error conservado: no se resolvió la posición relativa del flúor y los otros sustituyentes.',
'Z021':'Daño: una pérdida compatible con NH3 se interpretó con demasiada especificidad.',
'Z025':'Daño: dar más peso a componentes individuales empeoró el resultado de la base combinada.',
'Z027':'Daño: la explicación de parte de los fragmentos favoreció una estructura incorrecta.',
'Z050':'Daño: la pérdida de formaldehído no distinguió las dos disposiciones del alcohol.',
'Z094':'Corrección: hipótesis H2O+N2 y acuerdo de los motores originales. Falta confirmar la regla en casos nuevos.',
'Z098':'Daño: mejores puntuaciones de algunos modelos no bastaron para superar la mezcla final.'}

def esc(x): return html.escape(str(x),quote=True)
def drawing(smiles):
    mol=Chem.MolFromSmiles(smiles); assert mol is not None
    drawer=rdMolDraw2D.MolDraw2DSVG(360,220)
    drawer.DrawMolecule(mol);drawer.FinishDrawing()
    return drawer.GetDrawingText().split('<svg',1)[1].join(['<svg',''])

rows=read('post_unblind/audited_cases.json'); answers=read('sealed/answer_key.json')
cards=[]
for row in rows:
    mid=row['case_id']; q=read(f'teacher/dossiers/{mid}.json'); d=read(f'teacher/decisions/{mid}.json')
    cs={c['candidate_id']:c for c in q['candidates']}
    outcome='Corrección' if row['corrected'] else 'Daño' if row['damaged'] else 'Error conservado' if row['teacher_rank']!=1 else 'Acierto conservado'
    tag='bad' if row['damaged'] else 'good' if row['corrected'] else ''
    order=d['ranked_prefix']; views=', '.join(f"{v['view_id']} {v['adduct']} {v['energy_ev']} eV" for v in q['views'])
    originals=''.join(f'<dt>{label}</dt><dd>{esc(d[field])}</dd>' for field,label in
        [('evidence_summary','Evidencia registrada a ciegas'),('rival_comparison','Comparación con rivales'),('counterevidence','Contraevidencia'),('uncertainty','Incertidumbre')])
    diagrams='<div class="molecule"><strong>Respuesta real (revelada después): '+esc(row['true_candidate'])+'</strong>'+drawing(answers[mid]['smiles'])+'</div>'
    if order[0]!=row['true_candidate']:
        diagrams+='<div class="molecule"><strong>Primera elección del maestro: '+esc(order[0])+'</strong>'+drawing(cs[order[0]]['smiles'])+'</div>'
    cards.append(f'''<details class="{tag}" id="{mid}"><summary>{mid} · {outcome} · posición correcta: base {row['baseline_rank']} → maestro {row['teacher_rank']}</summary>
<p>Elecciones congeladas: {esc(' → '.join(order))}. Confianza subjetiva: {d['confidence']:.2f} (no calibrada).</p>
<p>{esc(views)}</p><div class="structures">{diagrams}</div><p>{esc(ERRORS.get(mid,'Se conserva la justificación original; no se reescribió después de conocer el resultado.'))}</p>
<dl>{originals}</dl><p><a href="teacher/decisions/{mid}.json">Decisión original</a> · <a href="teacher/dossiers/{mid}.json">Datos y 25 candidatos</a></p></details>''')

head='''<!doctype html><html lang="es"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>R23 · Resultado auditado</title>
<style>body{font:17px/1.55 system-ui,sans-serif;color:#183047;background:#f5f7fa;margin:auto;padding:24px;max-width:1120px}h1{line-height:1.15}table{border-collapse:collapse;width:100%;background:white}th,td{padding:12px;border-bottom:1px solid #ccd5df;text-align:left}.notice,details{background:white;border:1px solid #cdd6e0;border-radius:8px;padding:16px;margin:16px 0}summary{cursor:pointer;font-weight:650}.bad{border-left:6px solid #b73e3e}.good{border-left:6px solid #258059}.structures{display:flex;flex-wrap:wrap;gap:16px}.molecule{flex:1 1 300px;max-width:100%;min-width:0}.molecule svg{width:100%;height:auto;max-width:360px}dt{font-weight:650;margin-top:12px}dd{margin-left:0}a{color:#125d95}pre{white-space:pre-wrap;overflow-wrap:anywhere;font:inherit}p,dd{overflow-wrap:anywhere}@media(max-width:450px){body{padding:12px}th,td{padding:8px;font-size:14px}.molecule{flex-basis:100%}}</style>
<h1>R23: el maestro empeoró la base en este piloto</h1>
<p>100 decisiones individuales congeladas antes de abrir respuestas. Panel Enveda-180. Resultado auditado el 2 de noviembre de 2026.</p>
<table><tr><th>Medida</th><th>Base completa</th><th>Maestro</th></tr><tr><td>Primera elección correcta</td><td>98 / 100</td><td>93 / 100</td></tr><tr><td>Respuesta entre las primeras tres</td><td>100 / 100</td><td>100 / 100</td></tr><tr><td>MRR@25</td><td>0.990000</td><td>0.961667</td></tr></table>
<p><strong>7 cambios de primera elección: 1 corrección y 6 daños.</strong> Conservar la base. No entrenar un alumno para imitar estas elecciones.</p>
<div class="notice"><strong>Qué significa este 98%:</strong> las moléculas eran nuevas para nuestro historial, pero estaban en el conjunto con el que se reajustaron pesos públicos. Retirar sus espectros de referencia no elimina esa exposición. Este resultado no predice el puntaje de Kaggle ni una medalla. MRR usa un prefijo manual y la cola automática congelada.</div>
<p><a href="RESULTS.txt">Informe completo</a> · <a href="NEXT_STEPS.txt">Próximos pasos propuestos</a> · <a href="result_audit.json">Auditoría</a> · <a href="teacher/final_freeze.json">Compromiso previo a respuestas</a></p>
<p>Casos decisivos: ''' + ' · '.join(f'<a href="#{k}">{k}</a>' for k in ERRORS) + '''</p>
<h2>Los 100 casos, incluidos todos los fallos</h2><p>“Posición correcta” indica en qué lugar de la lista quedó la respuesta revelada al final. Los dibujos de las respuestas se añadieron después de evaluar. Las cuatro justificaciones se muestran en su inglés original para conservar el registro previo; no son mecanismos químicos demostrados.</p>'''
document=head+'\n'.join(cards)+'</html>'
class Check(HTMLParser):
    def __init__(self):super().__init__();self.cases=[];self.svgs=0;self.links=[]
    def handle_starttag(self,tag,attrs):
        at=dict(attrs)
        if tag=='details':self.cases.append(at['id'])
        if tag=='svg':self.svgs+=1
        if tag=='a':self.links.append(at['href'])
check=Check();check.feed(document)
assert len(check.cases)==len(set(check.cases))==100 and check.svgs==107
assert all(not link.startswith(('http:','https:')) for link in check.links)
for name,content in [('RESULTS.txt',RESULTS),('NEXT_STEPS.txt',NEXT)]:
    previous=P/'post_unblind'/('previous_'+name)
    if not previous.exists():previous.write_bytes((P/name).read_bytes())
    (P/name).write_text(content,encoding='utf-8')
(P/'REPORT.html').write_text(document,encoding='utf-8')
for link in check.links:
    assert link.startswith('#') or (P/link).is_file(),link
now=datetime.now(timezone.utc).isoformat()
state=read('launch_state.json')
state.update(status='COMPLETE_AUDITED_TEACHER_SIGNAL_REJECTED',remote_stage='COMPLETE',
             teacher_decisions=100,actual_teacher_decisions=100,answers_opened_by_assistant=True,
             answer_file_opened_by_assistant=True,answers_opened_only_after_all_decisions_frozen=True,
             student_training=False,student_export='DEVELOPMENT_ONLY',signal_gate_pass=False,
             evaluation=E,last_verified_utc=now,actual_runtime_seconds=4309.417403925)
save('launch_state.json',state)
status=P.parent/'STATUS.txt'
entry=(f'\n\n{now} R23 COMPLETE AUDITED: GPUv1 1h11m49s,basePASS0errors0placeholders;'
       '655reference spectra/100identities removed,0remaining,fullcatalogues.100realindividualdecisions'
       'frozen05:02:19.607UTCbeforeunblind05:02:24.792UTC. BaselineTop1 98/100->teacher93/100;'
       'Top3 100/100both;MRR.990000->.961667,delta-.028333CIidentity[-.058333,-.001667],'
       'scaffold[-.058335,-.001700].7changes:1correctedZ094/6damagedZ007,Z021,Z025,Z027,Z050,Z098;'
       'Z019unresolvedrank2;promotiongateFAIL,keepbase,noimitationtraining.100new-own-historyEnveda180,'
       'publicfinalneuralexposure100/100,notLB/notunseen-backbone/notmedalestimate;rareP/B/Si/Se/I0.'
       '218hashes/2600keys/100rankings/400rationalefields/20000bootstrapsauditPASS;100developmentexamples'
       'exported,nostudenttrained. REPORT.html100cases107structures. No newGPU/submission/publication/'
       'GitHubpush/automation;R21/R22unchangedandnotrechecked. SeeR23/RESULTS.txt,NEXT_STEPS.txt.\n')
if 'R23 COMPLETE AUDITED: GPUv1 1h11m49s' not in status.read_text(encoding='utf-8'):
    with status.open('a',encoding='utf-8') as f:f.write(entry)
for name,digest in F['hashes'].items(): assert sha(name)==digest
save('closeout_manifest.json',dict(status='COMPLETE',utc=now,teacher_adopted=False,student_trained=False,
    report_cases=100,structure_diagrams=107,html_parse_and_local_links_pass=True,
    hashes={name:sha(name) for name in ['RESULTS.txt','NEXT_STEPS.txt','REPORT.html','evaluation.json',
            'result_audit.json','teacher/final_freeze.json','unblind_receipt.json','student/export_manifest.json']}))
print('R23 closeout written: 100 cases, 107 diagrams, all frozen decisions unchanged.')
