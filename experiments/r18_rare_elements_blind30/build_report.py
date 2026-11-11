"""Standalone diagnostic report from frozen decisions and audited results."""
from common import *
import ast,html
from rdkit import Chem
from rdkit.Chem.Draw import rdMolDraw2D

def esc(s):return html.escape(str(s))
def para(s):return '<p>'+esc(s)+'</p>'
def structure(smi):
    m=Chem.MolFromSmiles(smi);assert m is not None
    d=rdMolDraw2D.MolDraw2DSVG(420,260);d.drawOptions().padding=.08
    rdMolDraw2D.PrepareAndDrawMolecule(d,m);d.FinishDrawing();s=d.GetDrawingText();s=s[s.index('<svg'):]
    return re.sub(r"width='420px' height='260px'","width='100%' height='260px'",s)

e=read(HERE/'evaluation.json');post=read(HERE/'posthoc_analysis.json');audit=read(HERE/'audit.json')
assert audit['status']=='PASS'
cases={r['case_id']:r for r in read(HERE/'phase_A_cases.json')}
A={r['case_id']:r for r in read(HERE/'predictions_A.json')};B={r['case_id']:r for r in read(HERE/'predictions_B.json')}
for p in ('A','B'):assert sha(HERE/f'predictions_{p}.json')==read(HERE/f'freeze_{p}.json')['predictions_sha256']
methods=[('R13_8601','R13 · semilla principal fijada antes'),('R13_8602','R13 · segunda semilla'),('R13_8603','R13 · tercera semilla'),('three_seed_rrf','R13 · combinación de las tres'),('chemical_coverage','Cobertura química automática, sin entrenar'),('A','A · revisión química sin rankings aprendidos'),('B','B · revisión química con ayuda de R13')]
metricrows=[]
for key,label in methods:
    m=e['metrics'][key];cl='emphasis' if key in ('A','B') else ''
    metricrows.append(f'<tr class="{cl}"><th scope="row">{esc(label)}</th><td><b>{m["correct_top1"]}/30</b></td><td>{m["correct_top3"]}/30</td><td>{m["mrr25"]:.4f}</td></tr>')
names={'P':'Fósforo','I':'Yodo','Si':'Silicio','B':'Boro','Se':'Selenio'}
lessons={
'P':'Señales fuertes de fosfatos y grupos que retienen P. La cobertura ya acertaba los 11; no hay mejora manual adicional demostrada aquí.',
'I':'I− o fragmentos del resto de la estructura suelen bastar. Dos identidades se perdieron antes de ordenar candidatos.',
'Si':'Mayor oportunidad nueva: dos siloxanos cíclicos se rescatan por fórmulas y unidades repetidas; un silano alifático/aromático sigue sin resolverse.',
'B':'Un acierto con BO2− y fragmentos que retienen B. El otro caso quedó fuera por una masa compatible con deshidratación.',
'Se':'Un único diseleniuro, con excepción de esqueleto compartido declarada antes. Diagnóstico, sin estimación de generalización.'}
elementrows=[];supportrows=[]
for el in ('P','I','Si','B','Se'):
    s=post['per_element'][el];n=s['n'];m=s['methods'];exp=post['training_exposure']['counts'][el]
    elementrows.append(f'<tr><th scope="row">{names[el]} ({el})</th><td>{n}</td><td>{m["R13_8601"]["top1"]}/{n}</td><td>{m["chemical_coverage"]["top1"]}/{n}</td><td><b>{m["A"]["top1"]}/{n}</b></td><td>{n-s["truth_in_pool"]}</td><td>{esc(lessons[el])}</td></tr>')
    supportrows.append(f'<tr><th scope="row">{names[el]}</th><td>{exp["R6_positive_queries"]}</td><td>{exp["R6_unique_eligible_negative_structures"]}</td><td>{exp["R13_family_train_structures"]}</td></tr>')
missingrows=[]
for m in post['missing_candidate_diagnostics']:
    missingrows.append(f'<tr><th scope="row"><a href="#{m["case_id"]}">{m["case_id"]}</a> · {names[m["element"]]}</th><td>{m["observed_minus_true_Da"]:+.6f} Da<br>{m["observed_minus_true_ppm"]:+.2f} ppm</td><td>{esc(m["diagnosis"])}</td></tr>')

cards=[];overview=[];nstructures=0
for r in e['cases']:
    bid=r['case_id'];c=cases[bid];a=A[bid];b=B[bid];pp=post['cases'][bid];el=r['assigned_element']
    mc={m['candidate_id']:m for m in c['candidates']};truth=r['true_candidate_ids'][0] if r['true_candidate_ids'] else None
    def rank(method):
        if not r['truth_in_pool']:return 'Fuera'
        v=r['methods'][method]['rank'];return str(v) if v else '>25'
    state='acierto' if r['methods']['B']['top1'] else 'error';color='good' if state=='acierto' else 'bad'
    overview.append(f'<tr><td><a href="#{bid}">{bid}</a></td><td>{el}</td><td>{esc(pp["type"])}</td><td>{rank("R13_8601")}</td><td>{rank("chemical_coverage")}</td><td>{rank("A")}</td><td>{rank("B")}</td><td>{a["confidence"]}</td></tr>')
    variants={truth or 'FUERA':['Correcta · revelada después de fijar A/B']}
    for label,cid in [('Primera opción A',a['ranking'][0]),('Primera opción B',b['ranking'][0]),('R13 principal',r['methods']['R13_8601']['prediction'])]:variants.setdefault(cid,[]).append(label)
    figures=[]
    for cid,labels in variants.items():
        smi=r['true_smiles'] if cid=='FUERA' else mc[cid]['smiles'];formula=r['true_formula'] if cid=='FUERA' else mc[cid]['formula']
        figures.append(f'<figure><figcaption><b>{esc(" · ".join(labels))}</b><br>{cid} · {esc(formula)}</figcaption>{structure(smi)}</figure>');nstructures+=1
    views=[]
    for vi,v in enumerate(c['views']):
        raw=c['raw_views'][audit['raw_packed_alignment'][bid][vi]['raw_view_index']]
        acq=f"{v['view']} · {v['adduct']} · precursor {v['precursor_mz']:.5f} · {v['peak_count']} picos usados"
        meta=f"Instrumento: {raw['instrument_type'] or 'no informado'} · energía original: {raw['collision_energy_orig'] or 'no informada'} · unidad: {raw['collision_energy_orig_units']} · energía aceptada por R13: {v['energy_ev'] if v['energy_ev'] is not None else 'desconocida'}"
        rows=''.join(f'<tr><td>{p["mz"]:.5f}</td><td>{100*p["intensity"]:.1f}</td><td>{p["precursor_loss"]:.5f}</td></tr>' for p in v['peaks'][:12])
        views.append(f'<details><summary>{esc(acq)}</summary>{para(meta)}<div class="tablewrap"><table><thead><tr><th>m/z</th><th>Intensidad relativa (%)</th><th>Diferencia al precursor (Da)</th></tr></thead><tbody>{rows}</tbody></table></div></details>')
    rankrows=''.join(f'<tr><td>{i+1}</td><td>{a["ranking"][i]}</td><td>{b["ranking"][i]}</td></tr>' for i in range(len(a['ranking'])))
    candrows=''.join(f'<tr><td>{m["candidate_id"]}{" ✓" if m["candidate_id"]==truth else ""}</td><td>{esc(m["formula"])}</td><td>{m["precursor_error_ppm"]:+.3f}</td><td class="smiles">{esc(m["smiles"])}</td></tr>' for m in c['candidates'])
    abstain='Antes de corregir declaré que no afirmaría identidad exacta' if a['would_abstain_from_exact_identity'] else 'Propuse una identidad con la confianza indicada'
    correctlabel=truth or 'ausente de la lista; fallo conservado en el denominador'
    novelty='Identidad y fórmula nuevas; excepción de esqueleto compartido para el diagnóstico de Se' if r['novelty']!='strict' else 'Identidad, fórmula y esqueleto excluidos de los paneles supervisados/históricos declarados'
    cards.append(f'''<details class="case" id="{bid}" data-state="{state}" data-confidence="{a['confidence']}" data-element="{el}">
<summary><span class="badge {color}">{bid} · {el}</span> {esc(pp['type'])}<span class="result">Correcta — A: {rank('A')} · B: {rank('B')} · confianza {a['confidence']}</span></summary>
<div class="inside"><p><b>Respuesta: {esc(correctlabel)}.</b> {r['candidate_count']} candidatos · {len(c['views'])} espectros. {esc(abstain)}.</p>
<p class="muted">{esc(novelty)}. Fuente pública: {esc(r['source'])}. Competidores de la misma fórmula verdadera: {max(0,pp['same_true_formula_candidates']-1)}. Estas etiquetas se añadieron después de corregir.</p>
<div class="structures">{''.join(figures)}</div><div class="two"><section><h3>A · Texto registrado antes de ver modelos y respuestas</h3>{para(a['evidence'])}<h4>Objeciones guardadas</h4>{para(a['objections'])}<h4>Señal que investigar</h4>{para(a['research_signal'])}</section>
<section><h3>B · Texto con modelos, todavía sin respuestas</h3>{para(b['reason'])}<p>Primera opción: <b>{a['ranking'][0]} → {b['ranking'][0]}</b>. Confianza {b['confidence']}.</p></section></div>
<aside class="lesson"><h3>Interpretación posterior: no cuenta como nueva predicción</h3>{para(pp['lesson'])}</aside>
<h3>Espectros disponibles para la decisión</h3>{''.join(views)}
<details><summary>Rankings A/B sellados antes de corregir</summary><table><thead><tr><th>Puesto</th><th>A</th><th>B</th></tr></thead><tbody>{rankrows}</tbody></table><p>Prefijo manual, cola con la regla preregistrada. Las listas no se corrigieron después.</p></details>
<details><summary>Todos los candidatos y sus estructuras SMILES</summary><p>La fórmula es la de cada candidato, calculada uniformemente; no se entregó la fórmula correcta como pista.</p><div class="tablewrap"><table><thead><tr><th>ID</th><th>Fórmula</th><th>Error de precursor ppm</th><th>SMILES</th></tr></thead><tbody>{candrows}</tbody></table></div></details>
<details><summary>Todos los valores originales conservados en el expediente</summary><p>Incluye los arrays completos de los espectros seleccionados; no son todas las filas de train de la molécula. Identidad, fórmula real, fuente y etiquetas no se mostraron como respuesta durante A/B.</p><pre>{esc(json.dumps(c['raw_views'],ensure_ascii=False,indent=2))}</pre></details>
</div></details>''')

tree=ast.parse((ROOT/'experiments/r16_blind_expert20/build_report.py').read_text(encoding='utf-8'))
css=next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='css' for t in n.targets))
css+='\nhtml{scroll-behavior:auto}.case[hidden]{display:none}select{max-width:100%}.wide-note{overflow-wrap:anywhere}'
physical=read(HERE/'work/r10_features/physical_audit.json');infer=read(HERE/'inference_audit.json')
strict=post['novelty']['strict'];secondary=post['secondary_summary']
body=f'''<!doctype html><html lang="es"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>R18 · 30 moléculas con elementos poco representados · CASMI</title><style>{css}</style></head><body><main>
<header><div class="eyebrow">CASMI · R18 · 1 DE NOVIEMBRE DE 2026 · DIAGNÓSTICO COMPLETADO</div><h1>30 casos antes de entrenar: dónde hay señales y dónde faltan candidatos</h1>
<p class="lead">La revisión química eligió correctamente <b>26 de 30</b> estructuras y la cobertura automática, <b>24</b>. Los dos aciertos adicionales fueron siloxanos cíclicos. Pero un control posterior reveló que saber qué tipo de moléculas habíamos seleccionado facilita mucho esta prueba.</p>
<div class="metrics"><div class="metric"><b>26 / 30</b><span>Primera opción correcta · revisión A</span></div><div class="metric"><b>24 / 30</b><span>Control · cobertura química</span></div><div class="metric"><b>14 / 30</b><span>Modelo R13 · semilla principal</span></div></div>
<p class="note"><b>El control de sesgo cambia la conclusión:</b> una regla que sabe que todas las consultas contienen algún P/B/Si/Se/I alcanza <b>27/30</b> al restringir candidatos y aplicar cobertura. Fue diseñada después de corregir, para diagnosticar el sesgo, y no es un modelo general utilizable en test. Por eso <b>26/30 no demuestra generalización química ni ventaja sobre ese conocimiento previo</b>. No se entrenó ningún modelo.</p></header>

<section class="panel"><h2>Qué se revisó y qué significa acertar</h2>
<p>Son 30 moléculas distintas, con <b>53 espectros</b> y <b>285 candidatos</b>: 11 con fósforo, 12 con yodo, 4 con silicio, 2 con boro y 1 con selenio. Aquí “poco representado” se refiere a nuestros datos de aprendizaje; no a la abundancia del elemento en la naturaleza. El fósforo es común en biología, pero no aparece como consulta positiva en el entrenamiento R6 usado.</p>
<p>Acertar significa elegir una estructura entre los candidatos recuperados por masa. La clave de evaluación normaliza tautómeros y elimina estereoquímica: <b>no equivale a reconstruir desde cero ni a resolver estereoisómeros</b>. No se insertó la respuesta en la lista si la búsqueda por masa no la encontraba.</p>
<ol><li>Se fijó la selección mediante reglas e identificadores aleatorizados <b>antes de calcular modelos</b>, excluyendo los reservorios completos R16 (125) y R17 (127), además de paneles y consultas supervisadas registradas.</li>
<li>Los 29 casos principales tienen identidad, fórmula y esqueleto nuevos respecto a esas exclusiones. Para incluir Se se declaró previamente una excepción: identidad y fórmula nuevas, pero esqueleto acíclico ya visto.</li>
<li>A: espectros, metadatos, candidatos y calculador químico sin rankings aprendidos. B: acceso posterior a tres modelos congelados. Todas las decisiones se sellaron antes de abrir respuestas.</li>
<li>El mismo asistente sabía que el panel trataba de elementos raros. No recibió el elemento verdadero de cada caso, pero <b>ese conocimiento previo puede facilitar la decisión</b>. Cegamiento procedimental por archivos y hashes, no aislamiento de memoria.</li></ol>
<p>Además, <b>10 casos tenían solo dos candidatos</b>; en 23 de los 27 casos con respuesta recuperada no había otro candidato de la misma fórmula. Solo cuatro tenían competidores de igual fórmula. No se deben sumar estos porcentajes con R16/R17, seleccionados específicamente por ambigüedad.</p>
<p>En <b>21 de los 30 casos</b> solo un candidato contenía cualquiera de los cinco elementos objetivo. Este hecho explica gran parte de la facilidad del panel. La auditoría de sesgo posterior no cambia ninguna decisión A/B, pero sí impide interpretar sus aciertos como prueba suficiente de una nueva capacidad. En el test general no sabemos de antemano si la consulta contiene uno de estos elementos.</p>
<p class="muted">La preparación detectó espectros con arrays insuficientes pese a metadatos de picos válidos. Se detuvo antes de usar GPU, validó todos los elegibles y aplicó el filtro antes de fijar la muestra. No se sustituyeron casos según los resultados.</p></section>

<section class="panel"><h2>Resultados por elemento</h2><p>Se muestran <b>aciertos / casos</b>, no probabilidades futuras. Los fallos de recuperación permanecen en todos los denominadores.</p>
<div class="tablewrap"><table id="element-results"><thead><tr><th>Elemento</th><th>Casos</th><th>R13 principal</th><th>Cobertura</th><th>Revisión A</th><th>Respuesta fuera</th><th>Lectura útil</th></tr></thead><tbody>{''.join(elementrows)}</tbody></table></div>
<p>Excluyendo el diagnóstico de Se, A acertó <b>{strict['methods']['A']['top1']}/29</b>, cobertura {strict['methods']['chemical_coverage']['top1']}/29 y R13 principal {strict['methods']['R13_8601']['top1']}/29. Un caso de Se y dos de B son insuficientes para estimar fiabilidad por elemento.</p></section>

<section class="panel"><h2>La comparación que evita exagerar la mejora</h2>
<div class="tablewrap"><table id="new-results"><thead><tr><th>Método</th><th>Primera opción correcta</th><th>Correcta entre 3</th><th>MRR@25</th></tr></thead><tbody>{''.join(metricrows)}</tbody></table></div>
<p>MRR@25 da 1 punto a una respuesta primera, 1/2 a una segunda, 1/3 a una tercera y 0 fuera de los 25 puestos; luego promedia los 30 casos. No es un puntaje enviado a Kaggle.</p>
<p><b>A frente a la cobertura:</b> corrigió <a href="#E13">E13</a> y <a href="#E25">E25</a>, sin dañar aciertos. Son siloxanos cíclicos de seis y cinco unidades: <b>una misma familia química</b>, no dos familias independientes. Con solo dos diferencias, la prueba pareada descriptiva da p = 0.5; todavía no demuestra una mejora general.</p>
<p><b>B frente a A:</b> cambiaron tres primeras opciones de baja confianza (E04/E08/E24), sin corregir ninguna. El caso E04 pasó del puesto 5 al 6. Mantener señales químicas específicas frente al voto de las redes evitó otros cambios injustificados.</p>
<p>Confianza declarada antes de corregir: alta 23/23, media 2/2, baja 1/5. No son probabilidades calibradas. El acierto de baja confianza <a href="#E12">E12</a> no demuestra que se distinguiera de forma fiable la base y el azúcar del nucleótido.</p></section>

<section class="panel"><h2>Los cuatro fallos: tres de recuperación y uno de información insuficiente</h2>
<div class="tablewrap"><table><thead><tr><th>Caso</th><th>Masa observada menos masa real</th><th>Diagnóstico posterior</th></tr></thead><tbody>{''.join(missingrows)}</tbody></table></div>
<p>Las tres estructuras existían en el catálogo grande, pero la ventana fija de ±10 ppm las excluyó. <b>No se amplió la ventana ni se cambió el aducto después de ver la respuesta.</b> Un reordenador o una red más grande no puede seleccionar una identidad que no recibe.</p>
<p><a href="#E04">E04</a> sí tenía la respuesta: el silano C17 quedó quinto en A. Había buen ajuste de precursor, pero solo productos pequeños e inespecíficos bajo aducto amonio. La revisión no lo resolvió; una posibilidad de interferencia o anotación incorrecta sigue siendo hipótesis, no diagnóstico demostrado.</p></section>

<section class="panel"><h2>Qué habían visto realmente los modelos</h2>
<div class="tablewrap"><table id="exposure-results"><thead><tr><th>Elemento</th><th>Consultas positivas R6 /42.998</th><th>Estructuras en posibles negativos R6</th><th>Moléculas del entrenamiento auxiliar R13 /9.677</th></tr></thead><tbody>{''.join(supportrows)}</tbody></table></div>
<p><b>Corrección importante de interpretación:</b> cero positivos en R6 no significa que todo el sistema jamás haya visto esos elementos. Los candidatos negativos pueden contenerlos y R13 sí tiene ejemplos de entrenamiento de familias. Los conteos de negativos son del conjunto elegible, no un registro de qué se muestreó realmente en cada lote.</p>
<p>De las 30 identidades R18, <b>14 aparecen como candidatos negativos elegibles de R6</b>, aunque sus espectros no se usaron como consultas positivas. Por tanto, se evalúan consultas nuevas según el protocolo, no un sistema sin exposición previa a las estructuras.</p></section>

<section class="panel"><h2>Señales que conviene automatizar antes de entrenar</h2>
<ol><li><b>Recuperación robusta del candidato.</b> Revisar precisión del precursor, coherencia entre vistas y alternativas de aducto/pérdida neutra. E08/E24 apuntan al error de masa; E27 a un posible ion deshidratado. Fijar reglas en desarrollo y medir aumento de candidatos y falsos rescates en un conjunto nuevo; no elegir umbrales para rescatar estos tres casos.</li>
<li><b>Fórmulas exactas de varios productos, con átomos del aducto.</b> El motor actual acepta coincidencias dentro de <code>max(0.005 Da, 5 ppm)</code>; 0.005 Da equivale a unos 68 ppm a m/z 73. La revisión distingue composiciones cercanas que el contador mezcla. Mantener tolerancia según precisión verificada, sin asumir que todas las vistas son de alta resolución.</li>
<li><b>Conjuntos de señales de elementos y familias.</b> Para siloxanos: productos que retienen Si y diferencias cercanas a 74.0188 Da; para B: BO2− más productos orgánicos que retienen B; para P: pérdidas/iones de fosfato y evidencia del resto de la molécula; para I: I− cuando corresponda a la polaridad. Un pico aislado puede ser fondo o coincidencia. Este panel identifica hipótesis, pero el control de sesgo impide atribuir causalmente los dos aciertos adicionales a esas señales.</li>
<li><b>Preservar evidencia frente al modelo y permitir incertidumbre.</b> Estudiar cuándo una red desplaza una estructura químicamente coherente. El consenso de semillas no es garantía. Un caso sin candidato convincente debe activar diagnóstico de recuperación, no convertirse automáticamente en etiqueta de aprendizaje.</li></ol>
<p><b>Después de esa fase:</b> entrenar un reordenador supervisado pequeño con estas señales y compararlo con el baseline comunitario completo. Si hay suficientes moléculas raras etiquetadas, probar una red de grafos que aprenda entornos locales y composición. RL no es el primer experimento que estos resultados justifican.</p>
<p><b>Prueba siguiente propuesta, no iniciada:</b> al menos 200 consultas nuevas mezclando moléculas comunes y raras, sin revelar a quien decide a qué grupo pertenece cada una. Fijar reglas y comparar cada señal por separado, con desarrollo/evaluación separados por identidad y familia/esqueleto. Incluir isómeros difíciles y señales de fondo como controles. Evaluar si el espectro permite reconocer el elemento antes de filtrar candidatos. Para Se/B, conseguir más familias antes de prometer generalización. Estos 30 casos ya observados quedan como diagnóstico/desarrollo.</p></section>

<section class="panel"><h2>Columnas útiles y límites de lo que puede inferirse</h2>
<div class="tablewrap"><table><thead><tr><th>Datos disponibles</th><th>Uso en esta prueba</th><th>Oportunidad o límite</th></tr></thead><tbody>
<tr><td><code>ms2_mzs</code> y <code>ms2_normalized_intensities</code></td><td>R13 y cobertura: hasta 128 picos por vista. A: productos, pérdidas y composición.</td><td>Errores de masa, relaciones entre productos e isótopos presentes. No asumir que hay un espectro MS1 completo.</td></tr>
<tr><td><code>precursor_mz</code>, <code>adduct</code></td><td>Recuperación ±10 ppm, masa neutra y codificación del modelo.</td><td>Auditar redondeo, agua perdida y átomos añadidos por el aducto antes de culpar al reordenador.</td></tr>
<tr><td><code>instrument_type</code></td><td>Selección/diversidad y revisión A; no entra como categoría al encoder congelado.</td><td>Estimar calidad de masa con datos separados; no deducir precisión solo del nombre del aparato.</td></tr>
<tr><td><code>collision_energy_orig</code>, <code>collision_energy_ev</code>, <code>collision_energy_orig_units</code></td><td>Solo eV aceptados como energía física; NCE/V/desconocida se marcan según protocolo.</td><td>{secondary['unknown_eV_views']} de {secondary['views']} vistas no tienen eV utilizable. NCE no se convierte en energía absoluta universal.</td></tr>
<tr><td><code>ionization_mode</code>, <code>base_peak_intensity</code></td><td>Modo se refleja principalmente por el aducto; intensidad absoluta apoya selección, no es una concentración predicha.</td><td>No deducir concentración entre instrumentos a partir de intensidades normalizadas.</td></tr>
<tr><td>Fórmula, estructura e identidad correctas</td><td>Solo evaluación tras sellar A/B. Cada candidato sí aporta su propia estructura y fórmula.</td><td>No usar etiqueta correcta ni ID de molécula como característica predictiva.</td></tr>
</tbody></table></div>
<p><b>No merece una promesa de predicción con esta información:</b> configuración estereoquímica exacta cuando los espectros no la distinguen; historia tridimensional de las colisiones; energías de enlace exactas a partir de intensidad; concentración original; ni seguridad sobre un mecanismo solo porque una fórmula encaja. Estas son limitaciones de información, no problemas que una red o RL garantice resolver.</p></section>

<section class="panel"><h2>Mapa de los 30 casos</h2><p>Los números son el puesto de la estructura correcta, no probabilidades: 1 = primera opción; “Fuera” = ausente de la lista.</p><div class="tablewrap"><table><thead><tr><th>Caso</th><th>Elemento</th><th>Tipo estructural</th><th>R13</th><th>Cobertura</th><th>A</th><th>B</th><th>Confianza</th></tr></thead><tbody>{''.join(overview)}</tbody></table></div></section>
<h2>Expedientes: razonamiento guardado, respuestas y datos</h2><p>Los textos A/B son previos a corregir; las notas azules y las figuras de la respuesta se incorporaron después.</p>
<div class="controls"><label for="filter">Mostrar</label><select id="filter"><option value="all">Todos</option><option value="acierto">Aciertos</option><option value="error">Errores</option><option value="alta">Confianza alta</option><option value="P">Fósforo</option><option value="I">Yodo</option><option value="Si">Silicio</option><option value="B">Boro</option><option value="Se">Selenio</option></select><button id="expand">Abrir visibles</button><button id="collapse">Cerrar casos</button><span id="count" aria-live="polite">30 casos</span></div>
{''.join(cards)}
<footer><h2>Auditoría y archivos</h2><p><a href="PROTOCOL.txt">Protocolo previo</a> · <a href="predictions_A.json">Predicciones A</a> · <a href="predictions_B.json">Predicciones B</a> · <a href="evaluation.json">Resultados por caso</a> · <a href="posthoc_analysis.json">Diagnóstico posterior</a> · <a href="audit.json">Auditoría</a> · <a href="../r17_blind_replication20/REPORT.html">R17, población distinta</a></p>
<p>{audit['ranking_and_peak_checks']:,} comprobaciones de rangos/picos; 53 vistas alineadas con datos originales; 24 controles de encoder sin deriva; 8.192 comprobaciones de coincidencias CPU/GPU. Cálculo físico {physical['seconds']:.2f} s + inferencia {infer['seconds']:.2f} s, pico {infer['peak_gpu_gib']:.3f} GiB. CPU local limitada a un núcleo/hilo.</p>
<p>Sin entrenamiento, notebook Kaggle nuevo, submission, NIST ni publicación web. R10 separado, sin consultar sus resultados. El archivo interno <code>r10_baseline_0479.csv</code> es solo un adaptador de candidatos por masa: no se ejecutó MIDX 0.479 en esta revisión.</p>
<p class="hash">SHA256 A: {read(HERE/'freeze_A.json')['predictions_sha256']}<br>SHA256 B: {read(HERE/'freeze_B.json')['predictions_sha256']}<br>A sellada: {read(HERE/'freeze_A.json')['utc']}<br>B sellada: {read(HERE/'freeze_B.json')['utc']}<br>Respuestas abiertas: {read(HERE/'unblind_event.json')['utc']}</p>
</footer></main><script>
const cases=[...document.querySelectorAll('.case')];
function filterCases(){{const v=document.querySelector('#filter').value;for(const c of cases)c.hidden=!(v==='all'||c.dataset.state===v||c.dataset.element===v||(v==='alta'&&c.dataset.confidence==='alta'));document.querySelector('#count').textContent=cases.filter(c=>!c.hidden).length+' casos';}}
document.querySelector('#filter').addEventListener('change',filterCases);
document.querySelector('#expand').onclick=()=>cases.filter(c=>!c.hidden).forEach(c=>c.open=true);
document.querySelector('#collapse').onclick=()=>cases.forEach(c=>c.open=false);
function anchor(){{const el=document.getElementById(location.hash.slice(1));if(el&&el.classList.contains('case')){{document.querySelector('#filter').value='all';filterCases();el.open=true;}}}}
window.addEventListener('hashchange',anchor);anchor();
</script></body></html>'''
out=HERE/'REPORT.html';out.write_text(body,encoding='utf-8')
assert body.count('class="case"')==30
assert all(f'id="{bid}"' in body for bid in cases)
assert not re.search(r'(?:src|href)=[\"\']https?://',body)
result=dict(status='PASS',report=str(out),bytes=out.stat().st_size,cases=30,structures=nstructures,external_dependencies=0,sha256=sha(out),
    expected_filters=dict(acierto=26,error=4,alta=23,all=30,P=11,I=12,Si=4,B=2,Se=1))
save(HERE/'report_build.json',result);print(json.dumps(result))
