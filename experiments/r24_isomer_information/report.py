"""Human-readable, self-contained report and standard scientific figures."""
import os
from pathlib import Path
HERE=Path(__file__).resolve().parent;OUT=HERE/'results'
os.environ['MPLCONFIGDIR']=str(HERE/'plot_config')
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import base64,html,json,sys
import numpy as np,pandas as pd,pyarrow as pa
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from rdkit import Chem,RDLogger
from rdkit.Chem.Draw import rdMolDraw2D
pa.set_cpu_count(1);pa.set_io_thread_count(1);RDLogger.DisableLog('rdApp.*')
sys.path.insert(0,str(HERE));from similarity import NAMES
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def pct(x):return f'{100*x:.1f}%'.replace('.',',')
def pp(x):return f'{100*x:+.2f}'.replace('.',',')
def interval(m):return f"{pct(m['mean'])} [{pct(m['ci95'][0])}–{pct(m['ci95'][1])}]"
def picture(p):return 'data:image/png;base64,'+base64.b64encode(p.read_bytes()).decode()
def mol_svg(smi):
    d=rdMolDraw2D.MolDraw2DSVG(440,230);d.DrawMolecule(Chem.MolFromSmiles(smi));d.FinishDrawing()
    s=d.GetDrawingText();return s[s.index('<svg'):].replace("width='440px' height='230px'", "width='100%' height='230px'")
def table(headers,rows):
    return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+str(x)+'</th>' for x in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+str(v)+'</td>' for v in row)+'</tr>' for row in rows)+'</tbody></table></div>'
def main():
    evaluation=read(OUT/'evaluation.json');audit=read(OUT/'audit.json');struct=read(OUT/'structural_analysis.json');hard=read(OUT/'hard_case_analysis.json')
    assert audit['status']=='PASS_COMPUTATIONAL_AUDIT'
    plt.rcParams.update({'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,'font.size':11,'figure.facecolor':'#faf9f6','axes.facecolor':'#faf9f6'})
    palette=['#006d77','#26828b','#7e9d9b']
    strata={s['category']:s for s in hard['enveda_structural_strata']}
    order=['baja (<0.35)','media (0.35-0.65)','alta (0.65-0.85)']
    fig,axs=plt.subplots(1,2,figsize=(14.5,5.8),gridspec_kw={'width_ratios':[1.15,1]})
    points=[strata[k]['sqrt_win'] for k in order];means=np.array([p['mean']*100 for p in points]);errs=np.array([[p['mean']-p['ci95'][0] for p in points],[p['ci95'][1]-p['mean'] for p in points]])*100
    labels=[f"{lab}\n{strata[k]['identities']} moléculas · {strata[k]['formulas']} fórmulas" for lab,k in zip(['Estructuras poco parecidas','Parecido intermedio','Estructuras muy cercanas'],order)]
    axs[0].barh(np.arange(3),means,color=['#006d77','#409ca1','#cd6c38'],height=.55)
    axs[0].errorbar(means,np.arange(3),xerr=errs,fmt='none',ecolor='#243945',capsize=4)
    axs[0].set_yticks(np.arange(3),labels);axs[0].invert_yaxis();axs[0].set_xlim(0,111)
    for i,m in enumerate(means):axs[0].text(min(points[i]['ci95'][1]*100+2,102),i,f'{m:.1f}%',va='center',fontsize=11)
    axs[0].axvline(50,color='#8a8d91',ls=':',lw=1);axs[0].set_xlabel('Veces que la referencia correcta supera al isómero (%)')
    axs[0].set_title('La dificultad está en los vecinos cercanos',loc='left',fontweight='bold',pad=16)
    mult=[next(s for s in evaluation['multiview'] if s['source']==source and s['experiment']=='energies_20_40_60' and s['method']=='sqrt_cosine') for source in ['enveda-180','riken']]
    for i,g in enumerate(mult):
        v=g['metrics']['delta_auc'];point=v['mean']*100;lo,hi=np.array(v['ci95'])*100
        axs[1].errorbar(point,i,xerr=[[point-lo],[hi-point]],fmt='o',color=['#cd6c38','#006d77'][i],capsize=5,markersize=8)
        axs[1].text(hi+.4,i,f'{point:+.1f} pp',va='center')
    axs[1].set_yticks([0,1],['Enveda · 62 fórmulas','RIKEN · 64 fórmulas']);axs[1].set_ylim(1.7,-.7);axs[1].set_xlim(-3,16);axs[1].axvline(0,color='#70757a',ls='--');axs[1].set_xlabel('Cambio: 20/40/60 eV frente a 40 eV (pp)\nBarras: intervalo del 95% por fórmula')
    axs[1].set_title('Varias energías: efecto distinto\nsegún la fuente',loc='left',fontweight='bold',pad=16)
    fig.suptitle('R24 · información espectral entre isómeros',x=.03,ha='left',fontsize=18,fontweight='bold')
    fig.text(.03,.025,'Se comparan espectros medidos con referencias medidas. Estos porcentajes NO son el acierto de nuestro modelo en Kaggle.',fontsize=10,color='#49565e')
    fig.tight_layout(rect=[0,.09,1,.92],w_pad=3);fig.savefig(HERE/'r24_hallazgos.png',dpi=180);fig.savefig(HERE/'r24_hallazgos.svg');plt.close(fig)
    # A second plot makes the selection bias of the broad panel explicit.
    st={s['group']:s for s in struct['strata'] if s['axis']=='structural_similarity'}
    order2=order+['muy alta (>=0.85)'];labs=['Poco parecido','Intermedio','Alto','Muy alto\n(solo 6 pares)']
    fig,ax=plt.subplots(figsize=(10,4.7));values=[100*st[k]['fraction_all_three'] for k in order2]
    bars=ax.bar(labs,values,color=['#a9c6c6','#6aa7ac','#cd6c38','#b74835'])
    for bar,key,v in zip(bars,order2,values):
        s=st[key];label=f'{v:.2f}%' if v<.1 else f'{v:.1f}%';ax.text(bar.get_x()+bar.get_width()/2,v+1.5,f"{label}\n{s['all_three_high_similarity']}/{s['pairs']} pares",ha='center',va='bottom',fontsize=10)
    ax.set_ylim(0,67);ax.set_ylabel('Pares casi iguales en las tres energías (%)');ax.set_title('9.987 pares: la ambigüedad se concentra en estructuras cercanas',loc='left',fontweight='bold',pad=16)
    fig.text(.04,.015,'“Casi iguales” = coseno ≥0,95 en 20, 40 y 60 eV. Es una convención descriptiva, no una prueba de imposibilidad física.',fontsize=9)
    fig.tight_layout(rect=[0,.055,1,1]);fig.savefig(HERE/'r24_pares_ambiguos.png',dpi=180);plt.close(fig)
    singles=[s for s in evaluation['single_view'] if s['method']=='sqrt_cosine']
    rows=[[s['source'],s['identities'],s['formulas'],interval(s['metrics']['paired_auc']),pct(s['metrics']['top1']['mean'])] for s in singles]
    phase1=table(['Origen','Moléculas','Fórmulas','Referencia correcta supera a un isómero · IC95','Primera en su pequeño grupo'],rows)
    broadtable=table(['Parecido estructural','Pares','Casi iguales a las tres energías','Fracción'],[[s['group'],s['pairs'],s['all_three_high_similarity'],pct(s['fraction_all_three'])] for k in order2 for s in [st[k]]])
    mt=[]
    for s in evaluation['multiview']:
        if s['source']=='enveda-180' and s['method']=='sqrt_cosine':
            v=s['metrics']['delta_auc'];mt.append([s['experiment'],s['formulas'],pp(v['mean'])+' pp',f"[{pp(v['ci95'][0])}; {pp(v['ci95'][1])}]",s['corrected'],s['damaged']])
    multit=table(['Contraste','Fórmulas','Cambio','IC95 · pp','Decisiones corregidas','Decisiones dañadas'],mt)
    # Individual examples: fixed molecules from descriptive selection, fully sourced.
    raw=pd.read_parquet(HERE/'spectra_selected.parquet').set_index('row_id');zc=np.load(OUT/'pair_cache.npz');cache={tuple(map(int,k)):v for k,v in zip(zc['rows'],zc['scores'])}
    def score(a,b):return cache[tuple(sorted((a,b)))][0]
    examples=[];evidence=[]
    categories={'rescata_con_energias':'Varias energías corrigen la elección','dana_al_promediar':'Promediar energías estropea la elección','sigue_ambiguo':'Sigue confundiendo dos isómeros','ya_distinguible':'Ya se distingue con 40 eV'}
    for e in struct['examples']:
        p=e['pool'];qi=e['query_index'];ori=e['orientation'];rows40=p['rows'][1]
        negatives=[i for i in range(len(p['keys'])) if i!=qi];ni=max(negatives,key=lambda i:score(rows40[qi][ori],rows40[i][1-ori]))
        truth=str(raw.loc[rows40[qi][1-ori],'normalized_smiles']);rival=str(raw.loc[rows40[ni][1-ori],'normalized_smiles'])
        trows=[];peaks=[];ts=[];ns=[];details=[]
        for ce,rr in zip((20,40,60),p['rows']):
            qid=rr[qi][ori];tid=rr[qi][1-ori];nid=rr[ni][1-ori];qs=raw.loc[qid];tr=raw.loc[tid];nr=raw.loc[nid]
            a=score(qid,tid);b=score(qid,nid);ts.append(a);ns.append(b)
            trows.append([f'{ce} eV',f'{a:.3f}',f'{b:.3f}','Correcta' if a>b+1e-12 else 'Rival' if b>a+1e-12 else 'Empate'])
            mz=np.asarray(qs.mz);it=np.asarray(qs.it);tm=np.asarray(tr.mz);nm=np.asarray(nr.mz)
            exclusive=[]
            for i in np.argsort(-it):
                tol=np.maximum(.005,5e-6*np.maximum(mz[i],tm));tmatch=bool((np.abs(tm-mz[i])<=tol).any())
                tol=np.maximum(.005,5e-6*np.maximum(mz[i],nm));nmatch=bool((np.abs(nm-mz[i])<=tol).any())
                if tmatch and not nmatch:exclusive.append(dict(mz=float(mz[i]),intensity=float(it[i])))
                if len(exclusive)==3:break
            peaks.append(f"<li>{ce} eV: "+('; '.join(f"m/z {x['mz']:.4f} ({100*x['intensity']:.1f}% de intensidad)" for x in exclusive) if exclusive else 'no aparece un pico exclusivo de la referencia correcta con estos criterios')+'.</li>')
            details.append(dict(energy=ce,query_row=int(qid),correct_reference_row=int(tid),rival_reference_row=int(nid),score_correct=a,score_rival=b,query_peaks_supporting_correct_only=exclusive))
        trows.append(['Media fija',f'{np.mean(ts):.3f}',f'{np.mean(ns):.3f}','Comparación de este par'])
        examples.append('<details class="case"><summary>'+html.escape(categories[e['category']]+' · '+e['formula'])+'</summary>'+
          '<p>Se compara la consulta con una medición distinta de cada candidata. La identidad correcta se conoce en este diagnóstico; estos ejemplos se eligieron después del análisis para explicarlo.</p>'+
          '<div class="mols"><div><h4>Estructura correcta</h4>'+mol_svg(truth)+'</div><div><h4>Rival más fuerte a 40 eV</h4>'+mol_svg(rival)+'</div></div>'+
          table(['Energía','Parecido con la correcta','Parecido con el rival','Ganador de este par'],trows)+
          '<p>Picos de la consulta presentes en la referencia correcta y ausentes del rival, según la tolerancia fijada:</p><ul>'+''.join(peaks)+'</ul>'+
          '<p class="muted">Son coincidencias observadas de masa. No asignamos una fórmula química al fragmento ni inferimos qué enlace se rompió. El resultado del grupo completo puede depender de otras candidatas.</p></details>')
        evidence.append(dict(**e,rival_key=p['keys'][ni],rival_smiles=rival,views=details))
    (OUT/'examples_evidence.json').write_text(json.dumps(evidence,ensure_ascii=False,indent=2),encoding='utf-8')
    css='''body{font:17px/1.6 system-ui,sans-serif;background:#f7f6f2;color:#20323b;margin:0}main{max-width:1130px;margin:auto;padding:35px 25px 70px}h1{font-size:38px;line-height:1.17;max-width:900px}h2{font-size:25px;margin-top:42px}h3{font-size:21px}h4{margin:10px 0}p{max-width:1000px}.lead{font-size:21px}.tag{color:#006d77;font-weight:650}.note{background:#e3eeee;border-left:5px solid #006d77;padding:18px 22px;border-radius:4px}.warn{background:#f8eadf;border-color:#cd6c38}.cards{display:grid;grid-template-columns:repeat(3,1fr);gap:16px}.card{background:white;padding:18px;border:1px solid #d9dfdd;border-radius:9px}.number{font-size:35px;font-weight:700;color:#006d77}.muted{font-size:14px;color:#586973}img{width:100%;height:auto;border-radius:8px}.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;background:white;font-size:15px}th,td{padding:12px 13px;text-align:left;border-bottom:1px solid #dbe2e2}th{background:#e5eded}details{margin:16px 0;background:white;border:1px solid #d3dedb;border-radius:8px;padding:16px 20px}summary{font-weight:650;cursor:pointer}.mols{display:grid;grid-template-columns:1fr 1fr;gap:16px}.mols svg{max-width:100%}a{color:#006d77}code{font-size:13px;overflow-wrap:anywhere}li{margin:7px 0}@media(max-width:700px){main{padding:24px 14px}h1{font-size:29px}.cards,.mols{grid-template-columns:1fr}body{font-size:16px}th,td{padding:9px}h2{font-size:22px}}'''
    body=f'''<div class="tag">CASMI 2026 · R24 · 2 de noviembre de 2026</div>
<h1>Los isómeros cercanos son el siguiente problema que merece investigar</h1>
<p class="lead">Los espectros contienen diferencias útiles. El problema se vuelve mucho más difícil cuando las moléculas comparten una estructura muy parecida; clasificar solo su familia no resolverá esos casos.</p>
<div class="note warn"><strong>Qué medimos:</strong> parecido entre una consulta y espectros reales de referencia. <strong>No evaluamos nuestro modelo de Kaggle.</strong> No reconstruimos moléculas desconocidas, no entrenamos una red y estos porcentajes no predicen una medalla.</div>
<h2>El resultado que cambia nuestra prioridad</h2><div class="cards"><div class="card"><div class="number">99,7%</div>La referencia correcta gana frente a isómeros estructuralmente poco parecidos.</div><div class="card"><div class="number">94,3%</div>Gana cuando el parecido estructural es intermedio.</div><div class="card"><div class="number">64,2%</div>Gana entre estructuras muy cercanas. Solo 40 moléculas y 18 fórmulas: todavía un grupo pequeño.</div></div>
<p>Las tres cifras son probabilidades de victoria <em>entre dos referencias medidas</em>, con la fórmula ponderada para no multiplicar el peso de muchas mediciones del mismo grupo. La última tiene IC95 de 54,7–74,1%. Los grupos pueden compartir una molécula si tiene rivales de distinta dificultad.</p>
<img src="{picture(HERE/'r24_hallazgos.png')}" alt="La discriminación cae de 99,7 a 64,2 por ciento entre estructuras cercanas; combinar energías tiene una mejora incierta en Enveda y una mayor en RIKEN.">
<h2>Qué datos usamos y qué significa cada fuente</h2>
<p><strong>Enveda</strong> es la fuente producida por los organizadores, medida con timsTOF. Es la referencia principal de este estudio. <strong>RIKEN, MassBank, MoNA y MS-DIAL</strong> son colecciones externas incluidas en train; cambian instrumentos y condiciones. Se evalúan por separado porque pueden compartir registros.</p>
<p>Se revisaron los metadatos de 2.539.608 espectros públicos. El panel principal de Enveda terminó con <strong>276 moléculas, 120 fórmulas y 350 condiciones comparables</strong>. Los grupos tienen entre 2 y 6 candidatas, generalmente 2. El 93,1% global de victoria sobre un isómero no equivale a elegir entre 25 candidatas difíciles.</p>{phase1}
<p class="muted">Porcentaje de primer lugar: desempate fraccional en el pequeño grupo formado por diagnóstico. IC95 por remuestreo de fórmulas. No hay estimación sobre moléculas ausentes del catálogo ni sobre estructuras nuevas.</p>
<h2>¿Ayuda medir más de una energía?</h2>
<p>En el mismo conjunto de 62 fórmulas de Enveda, comparar con referencias a 40 eV da una victoria emparejada de 94,8%. Promediar 20, 40 y 60 eV da 95,6%: <strong>+0,81 puntos porcentuales, IC95 −1,21 a +2,82</strong>. No confirma una mejora. Se corrigen 4 decisiones y se dañan 2; son decisiones repetidas en dos orientaciones, no seis moléculas nuevas.</p>
<p>En RIKEN el contraste sí mejora en ese panel: +8,30 puntos, IC95 +4,35 a +12,79, con 64 fórmulas. Esto muestra que la ventaja depende del dominio y no debe trasladarse automáticamente a Enveda.</p>{multit}
<p class="muted">Los contrastes con 10 o 21 fórmulas son descriptivos. Las filas de distintas energías no incluyen ID de inyección: no se supone una trayectoria temporal de fragmentación de una misma adquisición.</p>
<h2>¿Hay espectros casi iguales entre moléculas distintas?</h2>
<p>El panel amplio contiene <strong>9.987 pares de isómeros, de 6.616 fórmulas</strong>, seleccionados por metadatos. Solo 124 pares (1,24%) tienen coseno ≥0,95 en las tres energías. Pero <strong>8.983 pares son estructuralmente poco parecidos</strong>; una cifra global pequeña oculta el problema difícil.</p>
<img src="{picture(HERE/'r24_pares_ambiguos.png')}" alt="La fracción de pares casi iguales en las tres energías sube con su semejanza estructural; el grupo más parecido solo tiene seis pares.">{broadtable}
<p>De los 124 pares casi iguales, <strong>123 comparten los mismos recuentos de los grupos funcionales medidos</strong> y 99 comparten el mismo esqueleto de anillos. Esa observación orienta hacia cambios de posición, entorno local y conectividad fina, pero no clasifica por sí sola todos los pares como isómeros de posición.</p>
<p class="note warn">Este panel amplio no contiene casos con B, P, Si, Se o I. No permite concluir que las señales generalizan a esos átomos. “Casi iguales” tampoco significa físicamente imposibles de distinguir: es un umbral descriptivo de una representación concreta.</p>
<h2>Cuánto se solapan con la variación de las réplicas</h2>
<p>Para Enveda [M+H]+ se fijó un umbral de parecido de 0,824 usando únicamente fórmulas de calibración. En otras fórmulas acepta el 96,3% de las comparaciones correctas y también el 21,6% de las comparaciones con un isómero. Es posible que dos candidatas superen el umbral y que la correcta aún gane por una diferencia pequeña. No debe interpretarse ese 21,6% como una fracción irreducible de errores.</p>
<p>Los registros repetidos tienen una mediana de parecido de 0,969. Se eliminaron copias por hash, pero faltan identificadores de adquisición: son <strong>réplicas candidatas</strong>, no experimentos independientes certificados. Además, las moléculas con repeticiones son un subconjunto pequeño y sesgado del train.</p>
<h2>Ejemplos concretos: cuándo otra energía ayuda y cuándo perjudica</h2>
<p>Abre cada ejemplo para ver las dos estructuras, los puntajes y algunos picos diferenciales. Las explicaciones usan los datos y las respuestas conocidas del estudio; no son decisiones ciegas de un maestro.</p>{''.join(examples)}
<h2>Qué haría después</h2>
<ol><li><strong>Construir un panel de vecinos estructurales cercanos.</strong> Igual fórmula, mismo esqueleto y grupos funcionales, con diferencias pequeñas. Los 18 grupos de fórmula difíciles actuales sirven para desarrollar hipótesis, no para declarar una mejora robusta.</li>
<li><strong>Investigar evidencia diferencial.</strong> Qué picos apoyan a una candidata frente a su rival más próximo, cómo cambian sus intensidades y si son reproducibles. Contar solo picos coincidentes fue peor que usar intensidades en el contraste fijado.</li>
<li><strong>Medir la aportación sobre la base fuerte.</strong> Una diferencia visible entre espectros reales no garantiza que Sanpier, ICEBERG o nuestro ranker la predigan. Hace falta compararlo con el conjunto completo y documentar la exposición de cada modelo.</li>
<li><strong>Confirmar en datos separados.</strong> Las fórmulas y los casos revisados aquí quedan para desarrollo. No elegir pesos con ellos y presentarlos después como un test nuevo.</li></ol>
<p>No empezaría un entrenamiento grande ni RL con esta evidencia. Tampoco cambiaría los pesos de envío: el siguiente hito es una señal que distinga candidatos cercanos y aporte algo por encima de la base pública.</p>
<details><summary>Método, auditoría y límites</summary><p>Condiciones iguales de fuente, instrumento, aducto, polaridad y energía individual eV; precursor a ≤10 ppm; claves distintas de métrica y fórmula igual. Se retiran precursor y picos de baja intensidad con reglas fijadas antes de medir. Nueve comparadores predefinidos, sin pesos entrenados ni datos NIST.</p>
<p>Se reconstruyeron 71.478 métricas de consulta/método y 6.750 del contraste multivista. Se comprobaron 32 filas originales y 200 asignaciones óptimas de picos. Una comprobación adicional calculó asignación óptima en las 53.327 comparaciones: cambia una decisión Top1 de Enveda y la mejora multienergía pasa de +0,81 a +0,40 puntos; sigue sin confirmarse. La clasificación de los 124 pares casi iguales no cambia.</p>
<p>Calibración y evaluación no comparten fórmulas ni identidades. La auditoría es un programa separado escrito por el mismo asistente, no un revisor externo. La clasificación estructural es descriptiva y posterior al cálculo. No se abrieron reservas de R21/R22, ni se entrenaron modelos, usaron GPU, publicaron datasets o enviaron submissions.</p>
<p>Columnas usadas para comparar espectros: ms2_mzs, ms2_normalized_intensities, precursor_mz. Columnas para formar/filtar grupos: normalized_smiles, clave de métrica derivada, molecular_formula, ingest_lib, instrument_type, adduct, ionization_mode, collision_energy_ev, collision_energy_orig_units, precursor_error_ppm y num_peaks. No se utilizó molecule_id como señal. Fórmula y estructura verdadera se usan para construir el diagnóstico, por eso no es inferencia ciega.</p>
<p>Métodos: <a href="https://matchms.readthedocs.io/en/latest/api/matchms.similarity.CosineGreedy.html">documentación oficial de emparejamiento por coseno</a>; <a href="https://pmc.ncbi.nlm.nih.gov/articles/PMC11492813/">definición de similitud de entropía</a>. Se usa la fórmula matemática sin importar datos ni pesos del artículo.</p></details>
<p class="muted">Archivos reproducibles: PROTOCOL.txt, prepared_manifest.json, results/evaluation.json, results/audit.json, results/optimal_sensitivity.json y scripts de esta carpeta. R21/R22 permanecen en pausa.</p>'''
    doc='<!doctype html><html lang="es"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>R24 · Qué distinguen los espectros entre isómeros</title><style>'+css+'</style></head><body><main>'+body+'</main></body></html>'
    (HERE/'REPORT.html').write_text(doc,encoding='utf-8')
    print(json.dumps(dict(report=str(HERE/'REPORT.html'),examples=len(examples),figures=2,report_bytes=len(doc.encode())),ensure_ascii=False))
if __name__=='__main__':main()
