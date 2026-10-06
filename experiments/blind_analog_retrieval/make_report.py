"""Readable local report with RDKit vector molecule drawings; no new experiment."""
import json,html
from pathlib import Path
import numpy as np
from rdkit import Chem,RDLogger
from rdkit.Chem.Draw import rdMolDraw2D
HERE=Path(__file__).parent;ROOT=HERE.parents[1];OUT=HERE/'results'
RDLogger.DisableLog('rdApp.*')
metrics=json.loads((OUT/'metrics.json').read_text());labels=json.loads((OUT/'labels.json').read_text());rows=json.loads((OUT/'per_query.json').read_text())
manifest=json.loads((ROOT/'experiments/patterns_pilot/run_v3/split_manifest.json').read_text())['molecules'];info={r['key']:r for r in manifest}
with np.load(OUT/'retrieved_top100.npz') as z:top=z['joint_indices']
def drawing(smiles):
    m=Chem.MolFromSmiles(smiles);d=rdMolDraw2D.MolDraw2DSVG(430,270)
    rdMolDraw2D.PrepareAndDrawMolecule(d,m);d.FinishDrawing()
    return d.GetDrawingText().split('<?xml version=',1)[-1].split('?>',1)[-1] if d.GetDrawingText().startswith('<?xml') else d.GetDrawingText()
examples=[]
for successful in [True,False]:
    options=[i for i,r in enumerate(rows) if r['split']=='np_eval' and r['positive_references'] and (r['joint']['25']>0)==successful]
    if not options:continue
    i=min(options,key=lambda i:rows[i]['query']);q=rows[i]['query']
    matches=labels['relations'][i]
    relation=min(matches,key=lambda r:int(np.where(top[i]==r['reference_index'])[0][0]) if r['reference_index'] in top[i] else 1000)
    idx=relation['reference_index'];ref=labels['reference_keys'][idx]
    rank=str(int(np.where(top[i]==idx)[0][0])+1) if idx in top[i] else 'fuera de los primeros 100'
    description='Análogo recuperado entre los primeros 25' if successful else 'Análogo disponible, pero no recuperado entre los primeros 25'
    examples.append('<section><h2>'+description+'</h2><p>Posición de esta referencia: <b>'+rank+'</b>. Ejemplo ilustrativo del panel de productos naturales.</p><div class="pair"><div><h3>Referencia de la biblioteca</h3>'+drawing(info[ref]['smiles'])+'</div><div><h3>Molécula de evaluación</h3>'+drawing(info[q]['smiles'])+'</div></div><p>Grupos intercambiados: <code>'+html.escape(relation['reference_group'])+'</code> → <code>'+html.escape(relation['query_group'])+'</code>. El asterisco marca la unión al resto de la molécula.</p><p class="small">La estructura de la consulta se muestra para evaluar y explicar el resultado; no se proporcionó al buscador.</p></section>')
trs=[]
for key,title in [('validation','Selección'),('evaluation','Evaluación general'),('np_eval','Productos naturales')]:
    r=metrics[key];n=r['covered_queries'];retrieved=round(r['covered']['joint']['25']*n)
    trs.append(f'<tr><td>{title}</td><td>{r["queries"]}</td><td>{n}</td><td>{retrieved}</td><td>{r["covered"]["joint"]["25"]:.1%}</td><td>{r["all"]["joint"]["25"]:.1%}</td></tr>')
page='''<!doctype html><html lang="es"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>CASMI · E6: búsqueda ciega de análogos</title>
<style>body{font:16px/1.55 system-ui,sans-serif;color:#202b36;background:#f4f6f8;margin:0}main{max-width:1040px;margin:auto;padding:32px}h1{font-size:32px;line-height:1.2}h2{font-size:22px}h3{font-size:16px}section,.intro{background:white;border:1px solid #dde4eb;border-radius:12px;padding:24px;margin:20px 0}.small{color:#586677;font-size:14px}.pair{display:grid;grid-template-columns:1fr 1fr;gap:20px}.pair svg{width:100%;height:auto}table{width:100%;border-collapse:collapse;font-size:14px}th,td{text-align:left;border-bottom:1px solid #e2e7ec;padding:10px}code{background:#eef2f6;padding:3px 7px;border-radius:4px}.scroll{overflow-x:auto}@media(max-width:700px){main{padding:15px}.pair{grid-template-columns:1fr}}</style>
<main><p class="small">CASMI · Experimento E6 · 4 de octubre de 2026 · CPU</p><h1>Encontrar una molécula parecida sin conocer la estructura buscada</h1>
<div class="intro"><p>La biblioteca contenía <b>7,437 moléculas de referencia</b>. El buscador recibió los espectros de <b>2,140 consultas reservadas</b> y ordenó toda la biblioteca, sin usar sus estructuras verdaderas.</p><p>Consideramos útil una referencia que permite un cambio de grupo de hasta cuatro átomos mediante una sola unión, conservando una estructura central grande y la posición de unión. Es una definición restringida de análogo.</p></div>
<section><h2>Qué se logró</h2><div class="scroll"><table><thead><tr><th>Panel</th><th>Consultas</th><th>Con análogo</th><th>Encontrado en top25</th><th>Entre cubiertas</th><th>Sobre todas</th></tr></thead><tbody>'''+''.join(trs)+'''</tbody></table></div><p>En productos naturales, usar picos y pérdidas neutras juntos recuperó <b>22 de 48</b> casos posibles; usando solo picos se recuperaron <b>11 de 48</b>. Las otras 202 consultas no tenían un análogo admisible en esta biblioteca.</p><p><b>Encontrar un análogo no equivale a identificar la molécula.</b> Este experimento mide una etapa previa a generar y ordenar estructuras; no es un score del leaderboard.</p></section>'''+''.join(examples)+'''<section><h2>Cómo se conecta con la submission E7</h2><p>La variante E7 conserva el buscador del baseline y añade candidatos por cambios pequeños a partir de sus análogos. Mantiene los primeros cinco resultados del baseline y se ejecuta en Kaggle CPU. Su score evalúa esa variante completa; no es una repetición exacta del comparador de cosenos de E6.</p><p>El estado y el score de E7 se registran por separado en <code>submissions/small_group_e7/submission_ledger.json</code>. Este informe contiene resultados locales E6.</p></section></main></html>'''
(HERE/'report.html').write_text(page,encoding='utf-8')
print('Report saved:',HERE/'report.html')
