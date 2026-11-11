"""Standalone local scientific report; no network dependencies or publication."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
import hashlib,html,json,re
from html.parser import HTMLParser
from pathlib import Path
from rdkit import Chem
from rdkit.Chem.Draw import rdMolDraw2D
HERE=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def esc(s):return html.escape(str(s))
def spaced(s):
    s=re.sub(r'(?<=[a-záéíóúñ])(?=\d)|(?<=\d)(?=[a-záéíóúñ])',' ',s)
    s=re.sub(r'(?<=[a-záéíóúñ])(?=(?:C\d|B\d\d|R13|R16|GPU|NCE|CO\b|Cl\b|Na\b|NH3\b|HF\b|H2S\b|ID\b|[AB]\b))',' ',s)
    return re.sub(r'(?<=\d)(?=(?:Da|GiB|ppm|eV)\b)',' ',s)
def para(s):return '<p>'+esc(spaced(s))+'</p>'
def molecule(smi):
    m=Chem.MolFromSmiles(smi);drawer=rdMolDraw2D.MolDraw2DSVG(420,260);drawer.drawOptions().padding=.08
    rdMolDraw2D.PrepareAndDrawMolecule(drawer,m);drawer.FinishDrawing();svg=drawer.GetDrawingText();svg=svg[svg.index('<svg'):]
    svg=re.sub(r"width='420px' height='260px'","width='100%' height='260px'",svg)
    return svg
e=read(HERE/'evaluation.json');audit=read(HERE/'audit.json');cases={c['case_id']:c for c in read(HERE/'phase_A_cases.json')};A={c['case_id']:c for c in read(HERE/'predictions_A.json')};B={c['case_id']:c for c in read(HERE/'predictions_B.json')};post=read(HERE/'posthoc_analysis.json')['cases']
assert audit['status']=='PASS'
methods=[('R13_8601','R13 · semilla principal fijada antes'),('R13_8602','R13 · segunda semilla'),('R13_8603','R13 · tercera semilla'),('three_seed_rrf','R13 · combinación de las tres'),('chemical_coverage','Sólo cobertura de fragmentos'),('A','A · revisión ciega sin ranking R13'),('B','B · revisión con ayuda de R13')]
summary=[]
for key,label in methods:
    m=e['metrics'][key];summary.append(f'<tr class="{"emphasis" if key in ("A","B") else ""}"><th scope="row">{esc(label)}</th><td><b>{m["correct_top1"]}/20</b></td><td>{m["correct_top3"]}/20</td><td>{m["mrr25"]:.4f}</td></tr>')
cards=[];overview=[]
for r in e['cases']:
    bid=r['case_id'];c=cases[bid];a=A[bid];b=B[bid];pp=post[bid];mc={m['candidate_id']:m for m in c['candidates']};truth=r['true_candidate_ids'][0]
    def rank(method):
        value=r['methods'][method]['rank'];return str(value) if value else '>25'
    state='acierto' if r['methods']['B']['top1'] else 'error';color='good' if state=='acierto' else 'bad'
    overview.append(f'<tr><td><a href="#{bid}">{bid}</a></td><td>{esc(pp["type"])}</td><td>{rank("R13_8601")}</td><td>{rank("A")}</td><td>{rank("B")}</td><td>{a["confidence"]}</td></tr>')
    variants={}
    for lab,cid in [('Correcta',truth),('Mi primera opción A',a['ranking'][0]),('Mi primera opción B',b['ranking'][0]),('R13 principal',r['methods']['R13_8601']['prediction'])]:variants.setdefault(cid,[]).append(lab)
    structures=''.join(f'<figure><figcaption><b>{esc(" · ".join(labels))}</b><br>{cid} · {esc(mc[cid]["formula"])}</figcaption>{molecule(mc[cid]["smiles"])}</figure>' for cid,labels in variants.items())
    views=[]
    for vi,v in enumerate(c['views']):
        aligned=audit['raw_packed_alignment'][bid][vi];raw=c['raw_views'][aligned['raw_view_index']]
        acquisition=f"{v['view']} · {v['adduct']} · precursor {v['precursor_mz']:.5f} · {v['peak_count']} picos usados"
        metadata=f"Instrumento: {raw['instrument_type'] or 'no informado'} · energía original: {raw['collision_energy_orig'] or 'no informada'} · unidad: {raw['collision_energy_orig_units']} · energía que vio R13: {v['energy_ev'] if v['energy_ev'] is not None else 'desconocida'}"
        pts=''.join(f'<tr><td>{p["mz"]:.5f}</td><td>{100*p["intensity"]:.1f}</td><td>{p["precursor_loss"]:.5f}</td></tr>' for p in v['peaks'][:10])
        views.append(f'<details><summary>{esc(acquisition)}</summary>{para(metadata)}<div class="tablewrap"><table><thead><tr><th>m/z</th><th>Intensidad relativa al pico base (%)</th><th>Diferencia respecto al precursor (Da)</th></tr></thead><tbody>{pts}</tbody></table></div></details>')
    rankingrows=''.join(f'<tr><td>{i+1}</td><td>{a["ranking"][i] if i<len(a["ranking"]) else "—"}</td><td>{b["ranking"][i] if i<len(b["ranking"]) else "—"}</td></tr>' for i in range(max(len(a['ranking']),len(b['ranking']))))
    candrows=''.join(f'<tr><td>{m["candidate_id"]}{" ✓" if m["candidate_id"]==truth else ""}</td><td>{esc(m["formula"])}</td><td>{m["precursor_error_ppm"]:+.3f}</td><td class="smiles">{esc(m["smiles"])}</td></tr>' for m in c['candidates'])
    abstain='No afirmaría una identificación exacta' if a['would_abstain_from_exact_identity'] else 'Propuse una identificación, con la confianza indicada'
    card=f'''<details class="case" id="{bid}" data-state="{state}" data-confidence="{a['confidence']}">
<summary><span class="badge {color}">{bid}</span> {esc(pp['type'])}<span class="result">A: {rank('A')}ª · B: {rank('B')}ª · confianza {a['confidence']}</span></summary>
<div class="inside"><p><b>Respuesta: {truth}.</b> {r['candidate_count']} candidatos · {len(c['views'])} espectros · {esc(abstain)}. Los números A/B indican la posición de la respuesta correcta, no una probabilidad.</p>
<div class="structures">{structures}</div>
<div class="two"><section><h3>A · Lo que escribí antes de ver R13 y las respuestas</h3>{para(a['evidence'])}<h4>Objeciones registradas</h4>{para(a['objections'])}</section>
<section><h3>B · Lo que decidí después de ver R13, todavía a ciegas</h3>{para(b['reason'])}<p>Primera opción: <b>{a['ranking'][0]} → {b['ranking'][0]}</b>. Confianza: {b['confidence']}.</p></section></div>
<aside class="lesson"><h3>Lo que aprendemos después de corregir</h3>{para(pp['lesson'])}</aside>
<h3>Datos utilizados para la interpretación</h3>{''.join(views)}
<details><summary>Ver los dos rankings fijados antes de corregir</summary><table><thead><tr><th>Posición</th><th>A</th><th>B</th></tr></thead><tbody>{rankingrows}</tbody></table><p>El principio de cada lista fue ordenado manualmente; el resto usó la regla de cobertura declarada, sin consultar respuestas.</p></details>
<details><summary>Ver todos los candidatos y sus estructuras en SMILES</summary><p>El error ppm se calculó para todos los candidatos; no usa la fórmula verdadera.</p><div class="tablewrap"><table><thead><tr><th>ID</th><th>Fórmula</th><th>Error precursor ppm</th><th>SMILES</th></tr></thead><tbody>{candrows}</tbody></table></div></details>
<details><summary>Ver los valores originales de los espectros, sin recortar los arrays</summary><pre>{esc(json.dumps(c['raw_views'],ensure_ascii=False,indent=2))}</pre></details>
</div></details>'''
    cards.append(card)
css='''*{box-sizing:border-box}html{scroll-behavior:smooth}body{margin:0;background:#f3f5f8;color:#152238;font:16px/1.6 "Segoe UI",Arial,sans-serif}main{max-width:1160px;margin:auto;padding:42px 24px 72px}h1{font-size:clamp(28px,4vw,44px);line-height:1.18;max-width:850px;margin:8px 0 18px}h2{font-size:25px;line-height:1.25;margin:32px 0 16px}h3{font-size:18px;line-height:1.35}h4{margin-bottom:0}p{margin:12px 0}a{color:#185aaf}header,.panel{background:white;border:1px solid #dce3ec;border-radius:18px;padding:26px;margin-bottom:20px}.eyebrow{color:#4b5c74;font-weight:700;letter-spacing:.08em;font-size:13px}.lead{font-size:21px;max-width:900px}.metrics{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin:24px 0 10px}.metric{border-left:4px solid #387aaf;background:#f1f6fa;padding:15px;border-radius:8px}.metric b{font-size:32px;display:block;line-height:1.2}.metric span{display:block}.note{padding:17px 20px;border-left:4px solid #c28d20;background:#fff7e4;border-radius:8px}.tablewrap{overflow:auto}table{border-collapse:collapse;width:100%;font-size:15px}td,th{padding:11px 12px;border-bottom:1px solid #dce3ec;text-align:left;vertical-align:top}th{font-weight:600}thead{background:#edf1f7}tr.emphasis{background:#edf8f1}ol,ul{padding-left:24px}li{margin:12px 0}.two{display:grid;grid-template-columns:1fr 1fr;gap:26px}.case{background:#fff;border:1px solid #dce3ec;border-radius:13px;margin:12px 0;scroll-margin-top:20px}.case>summary{padding:20px;cursor:pointer;font-weight:650;list-style-position:inside}.result{display:block;margin:8px 0 0 54px;font-size:14px;font-weight:400;color:#4c5e76}.badge{display:inline-block;min-width:44px;padding:4px 7px;margin-right:8px;border-radius:6px;background:#edf1f7}.good{background:#d8efdf;color:#194b2b}.bad{background:#ffead3;color:#70430b}.inside{padding:0 24px 24px}.structures{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px}figure{margin:10px 0;border:1px solid #dce3ec;border-radius:10px;overflow:hidden;background:white}figcaption{padding:12px;background:#f3f5f9;font-size:14px}figure svg{display:block;width:100%;height:auto;min-height:180px}.lesson{background:#eef4fc;border-left:4px solid #417cb6;border-radius:8px;padding:12px 18px;margin:20px 0}details details{border:1px solid #e0e6ee;border-radius:8px;padding:12px 16px;margin:10px 0}details details summary{cursor:pointer;font-weight:600}.smiles{font:12px/1.55 Consolas,monospace;overflow-wrap:anywhere;max-width:500px}pre{font:12px/1.5 Consolas,monospace;white-space:pre-wrap;overflow-wrap:anywhere;max-height:440px;overflow:auto;background:#f4f6f8;padding:16px}select,button{font:inherit;border:1px solid #adbcd0;background:white;border-radius:7px;padding:8px 12px;color:#152238}button{cursor:pointer}.controls{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin:16px 0}small,.muted{color:#526278}.hash{overflow-wrap:anywhere;font:12px/1.6 Consolas,monospace}footer{margin-top:36px;padding:22px 0;border-top:1px solid #ccd6e4}@media(max-width:650px){main{padding:20px 12px 40px}header,.panel{padding:20px 16px}.metrics,.two,.structures{grid-template-columns:1fr}.metric b{font-size:27px}.metric{padding:12px}.case>summary{padding:16px}.inside{padding:0 15px 18px}.result{margin-left:0}table{font-size:13px}td,th{padding:9px 8px}.lead{font-size:18px}}@media print{body{background:white}main{max-width:none;padding:0}button,select,.controls{display:none}.case{break-inside:avoid}header,.panel{border:0;padding:12px 0}}'''
body=f'''<!doctype html><html lang="es"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>R16 · 20 moléculas a ciegas · CASMI</title><style>{css}</style></head><body><main>
<header><div class="eyebrow">CASMI · R16 · 1 DE NOVIEMBRE DE 2026 · PRUEBA CIEGA COMPLETADA</div><h1>¿Puedo reconocer moléculas ambiguas sin ver la respuesta?</h1>
<p class="lead">En esta prueba acerté <b>12 de 20</b> identidades antes de ver el ranking del modelo. Con ayuda de R13 acerté <b>11</b>, pero situé <b>19 respuestas entre las tres primeras</b>.</p>
<div class="metrics"><div class="metric"><b>12 / 20</b><span>Primera opción · revisión ciega A</span></div><div class="metric"><b>11 / 20</b><span>Primera opción · revisión asistida B</span></div><div class="metric"><b>19 / 20</b><span>Respuesta entre tres opciones · B</span></div></div>
<p>Hay señales útiles para investigar. También hubo interpretaciones químicas equivocadas y un acierto estropeado al seguir el modelo. Este informe conserva ambos.</p>
<p class="note"><b>Alcance:</b> son 20 casos seleccionados por ambigüedad, con candidatos de catálogo. No es una estimación del test oculto, de una medalla ni del rendimiento de la base pública MIDX 0.479.</p></header>
<section class="panel"><h2>Qué hicimos para que la prueba fuera ciega</h2>
<ol><li>Preparé un reservorio de125 moléculas fuera de las identidades, fórmulas y esqueletos usados en las exclusiones de entrenamiento/evaluación R6/R13. Después elegí20 por desacuerdo de modelos y margen pequeño, <b>sin mirar cuáles fallaban</b>.</li>
<li>Cada caso recibió un identificadorB01–B20 y entre4 y37 candidatos en orden aleatorio, recuperados por masa. Vi espectros, aductos, instrumentos, energías y estructuras de <b>todos</b> los candidatos. No busqué su identidad en internet.</li>
<li>Fijé y guardé las20 respuestasA antes de ver rankings R13. Después consulté sus tres semillas y fijéB. Sólo entonces abrí las respuestas reales.</li>
<li>Recalculé la clave de evaluación de412 candidatos, los rankings, las métricas y la correspondencia de50 espectros originales con las entradas del modelo. La auditoría pasó7.030 comprobaciones de rangos/picos.</li></ol>
<p><b>Qué significa “reconocer” aquí:</b> elegir una estructura de una lista; no inventarla desde cero. La respuesta estaba en los20 catálogos, aunque no se forzó su inclusión. La clave de la competencia elimina estereoquímica y normaliza tautómeros; acertarla no equivale a resolver todos los detalles estereoquímicos.</p>
<p class="muted">El cegamiento fue procedimental mediante archivos separados y hashes, no aislamiento garantizado de memoria ni un panel de químicos independientes. Las estructuras candidatas eran conocidas por el catálogo.</p></section>
<section class="panel"><h2>Comparación completa</h2><div class="tablewrap"><table><thead><tr><th>Método</th><th>Primera opción correcta</th><th>Correcta entre3</th><th>MRR@25</th></tr></thead><tbody>{''.join(summary)}</tbody></table></div>
<p><b>MRR@25</b> da1 punto si la respuesta está primera,1/2 si está segunda,1/3 si está tercera, etc.; después promedia los20 casos. No es un porcentaje de aciertos ni el puntaje Kaggle de este sistema.</p>
<p>La semilla8601 se fijó como comparador principal antes de seleccionar casos. Fue la peor de las tres en esta muestra: no sería correcto presentar su10% como el rendimiento general de R13. La segunda semilla acertó10/20. La combinación de tres se añadió como control diagnóstico antes de revelar las respuestas.</p>
<p>Contra el control de cobertura, A corrigió3 errores y no dañó aciertos. <b>Uno de esos3 fue un desempate arbitrario acertado</b> (B19): los ejemplos con una razón química más clara para investigar sonB01 yB04. Consultar R13 no añadió aciertos top1: estropeóB19, pero recuperó cuatro casos en el top3. La diferenciaMRR deB frente aA fue+0.008, con intervalo descriptivo que incluye cero.</p>
<p>Confianza declarada antes de corregir: <b>alta7/7</b>, media2/3, baja3/10 enA. Siete casos no bastan para convertir “alta” en una probabilidad fiable del100%.</p></section>
<section class="panel"><h2>Qué señales merece la pena comprobar en más moléculas</h2>
<ol><li><b>Calidad de masa y energía recuperada del instrumento.</b> B01 se reconoció leyendo deshidrataciones a masa nominal y10/25/40eV escritos dentro de <code>instrument_type</code>. La tolerancia fija de fragmentos lo dejaba sin explicación. Probar extracción de esa energía y tolerancia condicionada por instrumento/calidad.</li>
<li><b>Relaciones entre fragmentos.</b> B04 favoreció una región nitrogenada carbonilada con126→98. B19 mostró149→115 compatible con pérdidaH2S, pero no resolvió sus isómeros. Probar cadenas de pérdidas y consistencia con la conectividad, incluyendo rutas que superan dos cortes.</li>
<li><b>Confirmación por otra región o aducto.</b> B06, B17, B18 yB20 aportaron mitades complementarias, pérdidas de residuos o el mismo fragmento conH/Na. Estos casos también los acertó la cobertura simple: debemos demostrar qué añade la regla nueva.</li>
<li><b>Conservar incertidumbre y contradicciones.</b> B07 fue una interpretación plausible pero equivocada. B10/B13 enseñan que un fragmento pequeño aromático no prueba un precursor aromático. B14/B15 no tuvieron una explicación suficiente; el modelo tampoco lo resolvió.</li></ol>
<p><b>Siguiente validación propuesta, aún no ejecutada:</b> transformar dos o tres de estas ideas en variables reproducibles y compararlas en un panel nuevo de al menos200 moléculas, con el baseline comunitario completo, reglas fijadas de antemano y grupos separados por estructura. Estos20 casos pasan a ser desarrollo: no volver a usarlos como confirmación independiente.</p></section>
<section class="panel"><h2>Mapa de los20 casos</h2><p>La tabla muestra la <b>posición de la estructura correcta</b> dentro de cada ranking.1 significa acierto inmediato;2 significa que quedó segunda;&gt;25 significa que no apareció en los25 puestos entregados. No son probabilidades.</p><div class="tablewrap"><table><thead><tr><th>Caso</th><th>Tipo estructural después de revelar</th><th>R13</th><th>A</th><th>B</th><th>Confianza A</th></tr></thead><tbody>{''.join(overview)}</tbody></table></div></section>
<h2>Los20 expedientes, incluidos los errores</h2><p>Los identificadoresC01, C02… sólo tienen sentido dentro de su caso. Las explicacionesA/B son las guardadas antes de corregir; las notas azules se escribieron después y no cuentan como predicciones.</p>
<div class="controls"><label for="filter">Mostrar</label><select id="filter"><option value="all">Todos los casos</option><option value="acierto">Aciertos top1 asistidos</option><option value="error">Errores top1 asistidos</option><option value="alta">Confianza alta</option></select><button id="expand">Abrir casos visibles</button><button id="collapse">Cerrar casos</button><span id="count" aria-live="polite">20 casos</span></div>
{''.join(cards)}
<footer><h2>Archivos y límites de la conclusión</h2><p><a href="predictions_A.json">PrediccionesA congeladas</a> · <a href="predictions_B.json">PrediccionesB congeladas</a> · <a href="evaluation.json">Resultados completos</a> · <a href="phase_A_cases.json">Expedientes ciegos originales</a> · <a href="audit.json">Auditoría</a> · <a href="PROTOCOL.txt">Protocolo previo</a></p>
<p>Los intervalos/pruebas delJSON son descriptivos para esta muestra pequeña y seleccionada, sin garantía de extrapolación ni corrección por explorar varios contrastes. La mayor parte de los aciertos también es compatible con el calculador físico. Acertar una molécula no demuestra que cada ruta química escrita sea real.</p>
<p>Recursos: inferencia local con pesos congelados; dos etapas físicas/inferencia de15.75 y19.55s, pico de memoriaGPU0.19GiB. Sin entrenamiento, nueva ejecución Kaggle, submission, búsqueda de identidades ni publicación de estos expedientes. El experimentoR10 quedó separado.</p>
<p class="hash">SHA256 A: {read(HERE/'freeze_A.json')['predictions_sha256']}<br>SHA256 B: {read(HERE/'freeze_B.json')['predictions_sha256']}<br>A fijada: {read(HERE/'freeze_A.json')['utc']}<br>B fijada: {read(HERE/'freeze_B.json')['utc']}<br>Respuestas abiertas: {read(HERE/'unblind_event.json')['utc']}</p></footer>
</main><script>const cases=[...document.querySelectorAll('.case')];function filterCases(){{let v=document.querySelector('#filter').value;for(const c of cases)c.hidden=!(v==='all'||c.dataset.state===v||(v==='alta'&&c.dataset.confidence==='alta'));document.querySelector('#count').textContent=cases.filter(c=>!c.hidden).length+' casos';}}document.querySelector('#filter').addEventListener('change',filterCases);document.querySelector('#expand').onclick=()=>cases.filter(c=>!c.hidden).forEach(c=>c.open=true);document.querySelector('#collapse').onclick=()=>cases.forEach(c=>c.open=false);function anchor(){{const c=document.querySelector(location.hash||'#none');if(c&&c.classList.contains('case')){{c.hidden=false;c.open=true;}}}}window.addEventListener('hashchange',anchor);anchor();</script></body></html>'''
# Improve ordinary prose spacing without changing chemical structures or recorded files.
body=body.replace('de125','de 125').replace('elegí20','elegí 20').replace('las20','las 20').replace('los20','los 20').replace('de412','de 412').replace('de50','de 50').replace('pasó7.030','pasó 7.030').replace('entre4','entre 4').replace('y37','y 37').replace('entre3','entre 3').replace('menos200','menos 200')
class FormatProse(HTMLParser):
    def __init__(self):super().__init__(convert_charrefs=False);self.stack=[];self.out=[]
    def handle_starttag(self,tag,attrs):
        self.out.append(self.get_starttag_text())
        if tag not in ('meta','br','hr','input','img','link'):self.stack.append((tag,dict(attrs).get('class','')))
    def handle_startendtag(self,tag,attrs):self.out.append(self.get_starttag_text())
    def handle_endtag(self,tag):
        self.out.append('</'+tag+'>')
        for i in range(len(self.stack)-1,-1,-1):
            if self.stack[i][0]==tag:self.stack=self.stack[:i];break
    def handle_data(self,data):
        skip=any(t in ('svg','pre','script','style','code') or c=='smiles' or c=='hash' for t,c in self.stack)
        self.out.append(data if skip else spaced(data))
    def handle_entityref(self,name):self.out.append('&'+name+';')
    def handle_charref(self,name):self.out.append('&#'+name+';')
    def handle_decl(self,decl):self.out.append('<!'+decl+'>')
    def handle_comment(self,data):self.out.append('<!--'+data+'-->')
formatter=FormatProse();formatter.feed(body);body=''.join(formatter.out)
out=HERE/'REPORT.html';out.write_text(body,encoding='utf-8')
assert body.count('class="case"')==20 and body.count('class="structures"')==20
for bid in cases:assert f'id="{bid}"' in body
assert not re.search(r'(?:src|href)=[\"\']https?://',body),'Unexpected external dependency'
print(json.dumps(dict(report=str(out),bytes=out.stat().st_size,cases=20,structures=sum(len(set([r['true_candidate_ids'][0],A[r['case_id']]['ranking'][0],B[r['case_id']]['ranking'][0],r['methods']['R13_8601']['prediction']])) for r in e['cases']),external_dependencies=0)))
