"""Self-contained R17 report, built only from audited predictions/results."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
import ast,hashlib,html,json,re
from pathlib import Path
from rdkit import Chem
from rdkit.Chem.Draw import rdMolDraw2D
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def esc(s):return html.escape(str(s))
def para(s):return '<p>'+esc(s)+'</p>'
def molecule(smi):
    mol=Chem.MolFromSmiles(smi);assert mol is not None
    d=rdMolDraw2D.MolDraw2DSVG(420,260);d.drawOptions().padding=.08
    rdMolDraw2D.PrepareAndDrawMolecule(d,mol);d.FinishDrawing();s=d.GetDrawingText();s=s[s.index('<svg'):]
    return re.sub(r"width='420px' height='260px'","width='100%' height='260px'",s)
e=read(HERE/'evaluation.json');old=read(ROOT/'experiments/r16_blind_expert20/evaluation.json')
audit=read(HERE/'audit.json');post=read(HERE/'posthoc_analysis.json')
cases={r['case_id']:r for r in read(HERE/'phase_A_cases.json')}
A={r['case_id']:r for r in read(HERE/'predictions_A.json')};B={r['case_id']:r for r in read(HERE/'predictions_B.json')}
assert audit['status']=='PASS'
for p in ('A','B'):
    assert hashlib.sha256((HERE/f'predictions_{p}.json').read_bytes()).hexdigest()==read(HERE/f'freeze_{p}.json')['predictions_sha256']
methods=[('R13_8601','R13 · semilla principal fijada antes'),('R13_8602','R13 · segunda semilla'),('R13_8603','R13 · tercera semilla'),('three_seed_rrf','R13 · combinación de las tres'),('chemical_coverage','Cobertura automática de fragmentos'),('A','A · revisión química sin ranking R13'),('B','B · revisión química con ayuda de R13')]
summary=[];pooled=[]
for key,label in methods:
    m=e['metrics'][key];s=post['pooled40_descriptive'][key]
    klass='emphasis' if key in ('A','B') else ''
    summary.append(f'<tr class="{klass}"><th scope="row">{esc(label)}</th><td><b>{m["correct_top1"]}/20</b></td><td>{m["correct_top3"]}/20</td><td>{m["mrr25"]:.4f}</td></tr>')
    pooled.append(f'<tr><th scope="row">{esc(label)}</th><td>{old["metrics"][key]["correct_top1"]}/20</td><td>{m["correct_top1"]}/20</td><td><b>{s["correct_top1"]}/40</b></td><td>{s["correct_top3"]}/40</td><td>{s["mrr25"]:.4f}</td></tr>')
cards=[];overview=[];structure_count=0
for r in e['cases']:
    bid=r['case_id'];c=cases[bid];a=A[bid];b=B[bid];pp=post['cases'][bid]
    mc={m['candidate_id']:m for m in c['candidates']};truth=r['true_candidate_ids'][0] if r['true_candidate_ids'] else None
    def rank(method):
        if not r['truth_in_pool']:return 'Fuera'
        v=r['methods'][method]['rank'];return str(v) if v else '>25'
    state='acierto' if r['methods']['B']['top1'] else 'error';color='good' if state=='acierto' else 'bad'
    overview.append(f'<tr><td><a href="#{bid}">{bid}</a></td><td>{esc(pp["type"])}</td><td>{rank("R13_8601")}</td><td>{rank("A")}</td><td>{rank("B")}</td><td>{a["confidence"]}</td></tr>')
    variants={}
    variants[truth or 'FUERA']=['Correcta: revelada después de fijar A/B']
    for label,cid in [('Primera opción A',a['ranking'][0]),('Primera opción B',b['ranking'][0]),('R13 principal',r['methods']['R13_8601']['prediction'])]:variants.setdefault(cid,[]).append(label)
    structures=[]
    for cid,labels in variants.items():
        formula=r['true_formula'] if cid=='FUERA' else mc[cid]['formula'];smi=r['true_smiles'] if cid=='FUERA' else mc[cid]['smiles']
        structures.append(f'<figure><figcaption><b>{esc(" · ".join(labels))}</b><br>{cid} · {esc(formula)}</figcaption>{molecule(smi)}</figure>')
        structure_count+=1
    views=[]
    for vi,v in enumerate(c['views']):
        aligned=audit['raw_packed_alignment'][bid][vi];raw=c['raw_views'][aligned['raw_view_index']]
        acq=f"{v['view']} · {v['adduct']} · precursor {v['precursor_mz']:.5f} · {v['peak_count']} picos usados"
        meta=f"Instrumento: {raw['instrument_type'] or 'no informado'} · energía original: {raw['collision_energy_orig'] or 'no informada'} · unidad: {raw['collision_energy_orig_units']} · energía aceptada por R13: {v['energy_ev'] if v['energy_ev'] is not None else 'desconocida'}"
        pts=''.join(f'<tr><td>{p["mz"]:.5f}</td><td>{100*p["intensity"]:.1f}</td><td>{p["precursor_loss"]:.5f}</td></tr>' for p in v['peaks'][:12])
        views.append(f'<details><summary>{esc(acq)}</summary>{para(meta)}<div class="tablewrap"><table><thead><tr><th>m/z</th><th>Intensidad relativa al pico base (%)</th><th>Diferencia al precursor (Da)</th></tr></thead><tbody>{pts}</tbody></table></div></details>')
    rankrows=''.join(f'<tr><td>{i+1}</td><td>{a["ranking"][i]}</td><td>{b["ranking"][i]}</td></tr>' for i in range(len(a['ranking'])))
    candrows=''.join(f'<tr><td>{m["candidate_id"]}{" ✓" if m["candidate_id"]==truth else ""}</td><td>{esc(m["formula"])}</td><td>{m["precursor_error_ppm"]:+.3f}</td><td class="smiles">{esc(m["smiles"])}</td></tr>' for m in c['candidates'])
    abstain='No afirmaría una identidad exacta' if a['would_abstain_from_exact_identity'] else 'Propuse una identidad con la confianza indicada'
    correct_label=truth or 'ausente de la lista: fallo contado en los 20 casos'
    cards.append(f'''<details class="case" id="{bid}" data-state="{state}" data-confidence="{a['confidence']}">
<summary><span class="badge {color}">{bid}</span> {esc(pp['type'])}<span class="result">Puesto correcto — A: {rank('A')} · B: {rank('B')} · confianza {a['confidence']}</span></summary>
<div class="inside"><p><b>Respuesta: {esc(correct_label)}.</b> {r['candidate_count']} candidatos · {len(c['views'])} espectros. {esc(abstain)}.</p>
<div class="structures">{''.join(structures)}</div>
<div class="two"><section><h3>A · Decisión guardada antes de ver R13 y respuestas</h3>{para(a['evidence'])}<h4>Objeciones registradas</h4>{para(a['objections'])}</section>
<section><h3>B · Decisión con R13, todavía sin respuestas</h3>{para(b['reason'])}<p>Primera opción: <b>{a['ranking'][0]} → {b['ranking'][0]}</b>. Confianza: {b['confidence']}.</p></section></div>
<aside class="lesson"><h3>Interpretación después de corregir</h3>{para(pp['lesson'])}</aside>
<h3>Datos utilizados para interpretar</h3>{''.join(views)}
<details><summary>Ver los rankings A/B sellados antes de corregir</summary><table><thead><tr><th>Puesto</th><th>A</th><th>B</th></tr></thead><tbody>{rankrows}</tbody></table><p>El inicio fue ordenado manualmente; la cola usó la regla preregistrada. No se ajustó tras abrir respuestas.</p></details>
<details><summary>Ver todos los candidatos y sus estructuras SMILES</summary><p>La fórmula y el error de masa son de cada candidato, calculados para todos. La fórmula verdadera no se entregó como pista. Los IDs C01, C02… solo tienen sentido dentro de este caso.</p><div class="tablewrap"><table><thead><tr><th>ID</th><th>Fórmula</th><th>Error precursor ppm</th><th>SMILES</th></tr></thead><tbody>{candrows}</tbody></table></div></details>
<details><summary>Ver todos los valores espectrales originales disponibles en el expediente</summary><pre>{esc(json.dumps(c['raw_views'],ensure_ascii=False,indent=2))}</pre></details>
</div></details>''')
# Reuse audited layout only, without executing R16 code or modifying R16 artifacts.
tree=ast.parse((ROOT/'experiments/r16_blind_expert20/build_report.py').read_text(encoding='utf-8'))
css=next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='css' for t in n.targets))
prep=read(HERE/'preparation_audit.json');physical=read(HERE/'work/r10_features/physical_audit.json');infer=read(HERE/'inference_audit.json')
missing=post['missing_candidate_diagnostics'][0]
body=f'''<!doctype html><html lang="es"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>R17 · Segunda prueba ciega · CASMI · 20 moléculas nuevas</title><style>{css}</style></head><body><main>
<header><div class="eyebrow">CASMI · R17 · 1 DE NOVIEMBRE DE 2026 · PRUEBA COMPLETADA</div>
<h1>20 moléculas nuevas: la señal se repite, con límites claros</h1>
<p class="lead">La revisión química acertó <b>10 de 20</b> identidades; con ayuda del modelo, <b>11 de 20</b>. En ambas fases, <b>17 respuestas quedaron entre las tres primeras</b>.</p>
<div class="metrics"><div class="metric"><b>10 / 20</b><span>Primera opción correcta · química A</span></div><div class="metric"><b>11 / 20</b><span>Primera opción correcta · asistida B</span></div><div class="metric"><b>8 / 20</b><span>Control: cobertura de fragmentos</span></div></div>
<p>La revisión química corrigió dos errores del control de cobertura y no dañó sus aciertos. La ayuda posterior de R13 corrigió dos decisiones A y estropeó una. No se repitieron moléculas del primer piloto.</p>
<p class="note"><b>Alcance:</b> piloto seleccionado por ambigüedad y con estructuras candidatas de un catálogo. Estos porcentajes no estiman el test oculto, la base pública MIDX 0.479 ni la posibilidad de medalla. La base comunitaria completa no se ejecutó en esta prueba.</p></header>
<section class="panel"><h2>Cómo se mantuvo la prueba ciega</h2>
<ol><li>Preparación de <b>127 moléculas nuevas</b>, excluyendo identidades, fórmulas y esqueletos de todo el reservorio anterior de 125 y de los paneles/entrenamientos registrados. La auditoría de solapamiento pasó.</li>
<li>Selección de <b>20 casos por desacuerdo entre redes y margen pequeño</b>, sin consultar cuál era la respuesta correcta. Se recuperaron entre 4 y 34 candidatos por masa, sin forzar la inclusión de la respuesta.</li>
<li>Revisión A con espectros, metadatos, estructuras de todos los candidatos y coincidencias de cortes de enlaces. Guardé las 20 decisiones antes de ver rankings R13. Luego vi tres modelos congelados y sellé B. <b>Solo después abrí las respuestas.</b></li>
<li>Auditoría de <b>{post['secondary_summary']['candidate_rows']} candidatos, 47 espectros y 5.859 comprobaciones</b> de rankings/picos. Las predicciones selladas siguen intactas.</li></ol>
<p>“Reconocer” significa elegir la estructura correcta entre las propuestas, con una clave que normaliza tautómeros y elimina estereoquímica. No es reconstrucción de una molécula desconocida desde cero. Un cálculo de fragmentos permitido por uno o dos cortes no demuestra un mecanismo químico real.</p>
<p class="muted">El cegamiento fue procedimental, con archivos separados y hashes. El mismo asistente conocía las lecciones de R16: esto es una réplica prospectiva del procedimiento, no un analista independiente ni aislamiento garantizado de memoria.</p></section>
<section class="panel"><h2>Resultados de los 20 casos nuevos</h2>
<div class="tablewrap"><table id="new-results"><thead><tr><th>Método</th><th>Primera opción correcta</th><th>Correcta entre 3</th><th>MRR@25</th></tr></thead><tbody>{''.join(summary)}</tbody></table></div>
<p><b>MRR@25</b> premia la posición de la respuesta: 1 punto si queda primera, 1/2 si queda segunda, 1/3 si queda tercera, y 0 si está fuera de los 25 puestos. Luego promedia todos los casos. No es un porcentaje de aciertos ni un puntaje Kaggle obtenido por este sistema.</p>
<p>La semilla 8601 era el comparador principal fijado de antemano: acertó 7/20. Las otras acertaron 8/20 y 5/20; no se presenta la peor semilla como si representara al conjunto. El control de cobertura y la combinación de redes también estaban definidos antes de corregir.</p>
<p><b>A frente a cobertura:</b> corrigió B26 y B27; no estropeó ningún acierto. Son las dos nuevas hipótesis químicas con aporte adicional observado. <b>B frente a A:</b> corrigió B31 y B38; estropeó B37. B34 empeoró de tercera a séptima, aunque no era acierto top1 en ninguna fase.</p>
<p>La diferencia de primera opción entre B y el comparador principal es de cuatro casos. Con esta muestra pequeña no queda demostrada una mejora top1 general: la prueba pareada descriptiva da p = 0.289. El MRR mejora, pero sus intervalos también son exploratorios y no corrigen todas las comparaciones.</p>
<p>Confianza declarada antes de corregir: en A, <b>alta 8/8</b>, media 2/3 y baja 0/9; en B, alta 8/8, media 1/3 y baja 2/9. “Alta” no es una probabilidad calibrada del 100%.</p></section>
<section class="panel"><h2>Un fallo ocurrió antes de ordenar candidatos</h2>
<p><b>B21:</b> la estructura correcta existía en el catálogo grande, pero quedó fuera de la lista por un error observado de <b>{missing['observed_minus_true_ppm']:.2f} ppm</b>, mayor que la ventana fija de ±10 ppm. La masa neutra observada fue {missing['observed_neutral_mass']:.6f} y la de la estructura correcta {missing['true_exact_mass']:.6f} Da.</p>
<p>Ningún reordenador podía acertar ese caso. Se conserva como fallo en el denominador de 20; no amplié la ventana después para mejorar el resultado. Esto señala una investigación concreta: recuperación tolerante a la calidad del instrumento y una salida “ninguno de los candidatos encaja”, evaluadas con reglas fijadas en datos separados.</p></section>
<section class="panel"><h2>Los dos pilotos juntos: 40 identidades distintas</h2>
<div class="tablewrap"><table id="pooled-results"><thead><tr><th>Método</th><th>Primeros 20</th><th>Nuevos 20</th><th>Primera opción /40</th><th>Correcta entre 3 /40</th><th>MRR@25</th></tr></thead><tbody>{''.join(pooled)}</tbody></table></div>
<p>El resultado manual pasa de 12/20 a 10/20: la segunda tanda es menos fuerte, pero mantiene la ventaja frente a la cobertura simple (9/20 y 8/20). Juntos, A alcanza <b>22/40</b> frente a <b>17/40</b> del control. De esas cinco correcciones, una fue el desempate arbitrario acertado de R16/B19; no la atribuyo a una nueva señal química.</p>
<p>La asistencia no aumenta los aciertos top1 acumulados: A y B quedan en <b>22/40</b>. Sí mejora la lista corta, de <b>32/40 a 36/40</b> respuestas entre tres. La suma es descriptiva: ambos lotes fueron seleccionados por ambigüedad, no son una muestra aleatoria del test oculto.</p></section>
<section class="panel"><h2>Dónde están los nueve errores asistidos</h2>
<ul><li><b>5 casos de conectividad o isomería fina:</b> B22, B29, B33, B35 y B37. Se reconocen partes importantes, pero se confunde la posición de un grupo, un doble enlace o la conexión del carbonilo.</li>
<li><b>3 casos con interpretación espectral insuficiente:</b> B23, B34 y B36. Hay masas o vistas difíciles de reconciliar. No está probado si la causa es contaminación, aductos, precisión, reorganizaciones complejas u otra limitación.</li>
<li><b>1 caso de recuperación:</b> B21. La respuesta correcta fue excluida por el filtro de masa.</li></ul>
<p>Estas categorías se asignaron después de abrir respuestas. Son un diagnóstico para investigar, no una nueva evaluación ni probabilidades por familia.</p></section>
<section class="panel"><h2>Qué merece convertirse en una mejora reproducible</h2>
<ol><li><b>Fórmulas de fragmentos con error de masa coherente.</b> B26 y B27 añaden dos aciertos sobre la cobertura. Usar <code>ms2_mzs</code>, composición de cada candidato y <code>instrument_type</code> para puntuar varios productos conjuntamente. Penalizar fórmulas diferentes que coinciden solo por una tolerancia demasiado amplia.</li>
<li><b>Relaciones entre productos y pérdidas complementarias.</b> B24/B28/B39/B40 aportan ejemplos coherentes de polaridad, energía, pérdida de CO frente a C2H4 y acilo frente a azúcar. También los acertó la cobertura: todavía hay que demostrar aporte adicional al baseline.</li>
<li><b>Recuperación y abstención informadas por calidad.</b> Usar <code>precursor_mz</code>, <code>adduct</code>, instrumento y consistencia entre vistas para estudiar fallos como B21. No elegir ahora un umbral de 12 ppm porque justo rescate este caso.</li>
<li><b>Protección de evidencia química frente al modelo.</b> B37 muestra que una mayoría de redes puede estropear una buena elección; B34 que unanimidad no garantiza acierto. La regla de combinación necesita validación separada.</li></ol>
<p><b>Siguiente paso propuesto, no iniciado:</b> automatizar la primera señal y la recuperación por calidad; compararlas sobre el baseline comunitario completo en al menos 200 moléculas nuevas, separando desarrollo y evaluación por estructura. Los 40 casos ya vistos deben quedar como desarrollo, no volver a contarse como confirmación.</p></section>
<section class="panel"><h2>Mapa de los 20 casos</h2><p>Los números son el <b>puesto de la estructura correcta</b>, no probabilidades: 1 = acierto inmediato; 2 = segunda opción; “Fuera” = no estaba en la lista.</p><div class="tablewrap"><table><thead><tr><th>Caso</th><th>Tipo estructural revelado</th><th>R13</th><th>A</th><th>B</th><th>Confianza A</th></tr></thead><tbody>{''.join(overview)}</tbody></table></div></section>
<h2>Los 20 expedientes completos</h2><p>Los textos A/B son los guardados a ciegas; las notas azules son posteriores y no cuentan como predicciones. Las figuras de la respuesta correcta se añadieron después de corregir.</p>
<div class="controls"><label for="filter">Mostrar</label><select id="filter"><option value="all">Todos los casos</option><option value="acierto">Aciertos top1 asistidos</option><option value="error">Errores top1 asistidos</option><option value="alta">Confianza alta</option></select><button id="expand">Abrir casos visibles</button><button id="collapse">Cerrar casos</button><span id="count" aria-live="polite">20 casos</span></div>
{''.join(cards)}
<footer><h2>Auditoría y archivos</h2>
<p><a href="predictions_A.json">Predicciones A selladas</a> · <a href="predictions_B.json">Predicciones B selladas</a> · <a href="evaluation.json">Métricas y resultados por caso</a> · <a href="posthoc_analysis.json">Diagnóstico posterior y suma de 40</a> · <a href="audit.json">Auditoría</a> · <a href="PROTOCOL.txt">Protocolo previo</a> · <a href="../r16_blind_expert20/REPORT.html">Primer piloto R16</a></p>
<p>Se usaron modelos propios congelados y GPU local: cálculo físico {physical['seconds']:.2f} s e inferencia {infer['seconds']:.2f} s; pico de memoria {infer['peak_gpu_gib']:.3f} GiB. 24 controles del encoder sin deriva y 8.192 coincidencias CPU/GPU verificadas. Preparación local a un hilo. No hubo entrenamiento, notebook Kaggle nuevo ni submission para esta prueba.</p>
<p>El nombre interno <code>r10_baseline_0479.csv</code> es un adaptador del empaquetador con candidatos recuperados por masa; no contiene una nueva ejecución del baseline MIDX. No se usaron datos/pesos NIST, búsquedas de identidades en internet, ni IDs como señal predictiva.</p>
<p>La identidad correcta y la fórmula real solo se abrieron tras los sellos. El análisis posterior no modifica las decisiones. Las rutas químicas son hipótesis; incluso un acierto no demuestra que sean mecanismos reales.</p>
<p class="hash">SHA256 A: {read(HERE/'freeze_A.json')['predictions_sha256']}<br>SHA256 B: {read(HERE/'freeze_B.json')['predictions_sha256']}<br>A sellada: {read(HERE/'freeze_A.json')['utc']}<br>B sellada: {read(HERE/'freeze_B.json')['utc']}<br>Respuestas abiertas: {read(HERE/'unblind_event.json')['utc']}</p>
</footer></main><script>
const cases=[...document.querySelectorAll('.case')];
function filterCases(){{const v=document.querySelector('#filter').value;for(const c of cases)c.hidden=!(v==='all'||c.dataset.state===v||(v==='alta'&&c.dataset.confidence==='alta'));document.querySelector('#count').textContent=cases.filter(c=>!c.hidden).length+' casos';}}
document.querySelector('#filter').addEventListener('change',filterCases);
document.querySelector('#expand').onclick=()=>cases.filter(c=>!c.hidden).forEach(c=>c.open=true);
document.querySelector('#collapse').onclick=()=>cases.forEach(c=>c.open=false);
function anchor(){{const el=document.getElementById(location.hash.slice(1));if(el&&el.classList.contains('case')){{el.hidden=false;el.open=true;}}}}
window.addEventListener('hashchange',anchor);anchor();
</script></body></html>'''
out=HERE/'REPORT.html';out.write_text(body,encoding='utf-8')
assert body.count('class="case"')==20 and body.count('class="structures"')==20
for bid in cases:assert f'id="{bid}"' in body
assert not re.search(r'(?:src|href)=[\"\']https?://',body)
result=dict(status='PASS',report=str(out),bytes=out.stat().st_size,cases=20,structures=structure_count,
    expected_filters=dict(acierto=11,error=9,alta=8,all=20),external_dependencies=0,sha256=hashlib.sha256(out.read_bytes()).hexdigest())
(HERE/'report_build.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
print(json.dumps(result))
