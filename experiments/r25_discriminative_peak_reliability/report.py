"""Compact evidence report; no new predictions or parameter selection."""
import os
from pathlib import Path
HERE=Path(__file__).resolve().parent;OUT=HERE/'results';os.environ['MPLCONFIGDIR']=str(HERE/'plot_config')
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import base64,html,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def pct(x):return f'{x*100:.1f}%'.replace('.',',')
def ci(x):return pct(x['mean'])+' ['+pct(x['ci95'][0])+'; '+pct(x['ci95'][1])+']'
def table(head,rows):return '<div class="scroll"><table><tr>'+''.join('<th>'+html.escape(str(x))+'</th>' for x in head)+'</tr>'+''.join('<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in row)+'</tr>' for row in rows)+'</table></div>'
def main():
    result=read(OUT/'evaluation.json');base=read(OUT/'r10_component_diagnostic.json');audit=read(OUT/'audit.json')
    assert audit['status']=='PASS_COMPUTATIONAL_AND_SEPARATION_AUDIT'
    reps=[next(s for s in result['reproduction'] if s['source']=='enveda-180' and s['kind']=='exclusive_presence' and s['threshold']==t) for t in (.001,.01)]
    names=['sqrt_cosine','l1_all','l1_stable','random_equal_k'];labels=['Coseno: todo\nel espectro','Distancia L1:\ntodo el espectro','Solo diferencias\nestables','Mismo número\nde picos al azar']
    metrics=[next(s for s in result['metrics'] if s['source']=='riken' and s['arm']=='B_held_third_record' and s['method']==m) for m in names]
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'figure.facecolor':'#faf9f5','axes.facecolor':'#faf9f5'})
    fig,axs=plt.subplots(1,2,figsize=(13.8,5.8));x=np.arange(2)
    for dx,field,label,color in [(-.18,'retention','Reaparece en la misma molécula','#167d8d'),(.18,'reproducibility','Además sigue ausente en el rival','#d2793a')]:
        vals=np.array([r[field]['mean']*100 for r in reps]);axs[0].bar(x+dx,vals,width=.34,color=color,label=label)
        errs=np.array([[r[field]['mean']-r[field]['ci95'][0] for r in reps],[r[field]['ci95'][1]-r[field]['mean'] for r in reps]])*100
        axs[0].errorbar(x+dx,vals,yerr=errs,fmt='none',ecolor='#273841',capsize=4)
        for xx,value,rep in zip(x+dx,vals,reps):axs[0].text(xx,rep[field]['ci95'][1]*100+1.5,f'{value:.1f}%',ha='center')
    axs[0].set_xticks(x,['Picos ≥0,1% de intensidad\n18 fórmulas','Picos ≥1% de intensidad\n17 fórmulas']);axs[0].set_ylim(0,95);axs[0].set_ylabel('Marcadores reproducidos (%)');axs[0].legend(loc='upper left',frameon=False,fontsize=9)
    axs[0].set_title('Enveda: un pico “exclusivo”\nno siempre conserva esa propiedad',loc='left',fontweight='bold')
    vals=np.array([m['score']['mean']*100 for m in metrics]);errs=np.array([[m['score']['mean']-m['score']['ci95'][0] for m in metrics],[m['score']['ci95'][1]-m['score']['mean'] for m in metrics]])*100
    axs[1].bar(np.arange(4),vals,color=['#167d8d','#54a0a8','#d2793a','#b7c3c7'],width=.64)
    axs[1].errorbar(np.arange(4),vals,yerr=errs,fmt='none',ecolor='#273841',capsize=4)
    for i,value in enumerate(vals):axs[1].text(i,metrics[i]['score']['ci95'][1]*100+1.5,f'{value:.1f}%',ha='center')
    axs[1].set_xticks(np.arange(4),labels,fontsize=9);axs[1].set_ylim(0,105);axs[1].set_ylabel('Decisiones correctas entre dos referencias (%)')
    axs[1].axhline(50,color='#87959a',linestyle=':',linewidth=1);axs[1].text(1.5,51.5,'Elección aleatoria entre dos candidatas: 50%',ha='center',fontsize=8,color='#56666c')
    axs[1].set_title('RIKEN: seleccionar solo picos estables\npierde frente al espectro completo',loc='left',fontweight='bold')
    fig.suptitle('R25 · comprobar una señal antes de entrenarla',x=.03,ha='left',fontsize=18,fontweight='bold')
    fig.text(.03,.035,'RIKEN: 174 moléculas / 71 fórmulas; dos referencias por candidata y un tercer registro de evaluación. IC95 por fórmula.',fontsize=10)
    fig.text(.03,.005,'Estos diagnósticos usan referencias medidas y no representan el acierto del modelo ni una mejora en Kaggle.',fontsize=10,color='#56666c')
    fig.tight_layout(rect=[0,.11,1,.92],w_pad=3);fig.savefig(HERE/'r25_resultados.png',dpi=180);fig.savefig(HERE/'r25_resultados.svg');plt.close(fig)
    img='data:image/png;base64,'+base64.b64encode((HERE/'r25_resultados.png').read_bytes()).decode()
    rtable=table(['Regla RIKEN · tercer registro','Decisiones correctas · IC95'],[[label.replace('\n',' '),ci(m['score'])] for label,m in zip(labels,metrics)])
    btable=table(['Componente · mismos 151 pares R10','Victoria de la candidata correcta · IC95'],[[s['component'],ci(s['common_neural_ice_gl'])] for s in base['components'] if s['component'] in ['final','frozen','neural','ice','glacier']])
    allrepro=table(['Umbral de intensidad total','Fórmulas con marcadores','Reaparece','Conserva exclusividad'],[[pct(s['threshold']),s['retention']['formulas'],ci(s['retention']),ci(s['reproducibility'])] for s in result['reproduction'] if s['source']=='enveda-180' and s['kind']=='exclusive_presence'])
    text=f'''<p class="tag">CASMI 2026 · R25 · 2 de noviembre de 2026</p><h1>Las diferencias entre isómeros necesitan una prueba de reproducción</h1>
<p class="lead">La idea de usar picos que distinguen dos candidatas tiene sentido como hipótesis. En este piloto, muchos dejan de ser exclusivos en otra medición, y el filtro de diferencias estables no supera a usar todas las intensidades. No hay motivo para escalar esa regla a una red todavía.</p>
<div class="note"><strong>Qué evaluamos:</strong> reglas sobre espectros reales de referencia de candidatas conocidas. No entrenamos modelos ni estimamos un resultado del test. Los datos de R24/R10 ya eran conocidos: esta es investigación retrospectiva, no una nueva confirmación ciega.</div>
<img src="{img}" alt="Los picos exclusivos se reproducen parcialmente en Enveda; en RIKEN usar todas las intensidades supera al filtro de diferencias estables.">
<h2>1. Qué pasó con los picos exclusivos de Enveda</h2>
<p>Un marcador es un pico presente en una candidata y ausente en su rival en las referencias. Se define usando solo el primer registro y se comprueba en otro registro de cada molécula. Una cosa es que reaparezca en la misma molécula; otra es que además siga ausente en el rival.</p>
<p>Para marcadores de al menos 0,1% de intensidad total, reaparece el <strong>39,4%</strong> y conserva la exclusividad el <strong>24,7%</strong>. Al exigir al menos 1%, reaparece el 63,2%, pero la exclusividad se conserva en el 28,7%. El último porcentaje tiene mucha incertidumbre por el tamaño del panel.</p>{allrepro}
<p>Esto no significa que desaparezca el 75% de todos los fragmentos: medimos el subconjunto de picos que parecían <em>exclusivos frente a un isómero cercano</em>. Los picos compartidos también pueden aportar información a través de sus intensidades.</p>
<p>Una comprobación adicional sin agrupar masas mantiene el diagnóstico: para el primer umbral, reproducibilidad de exclusividad del 20,6–28,4% al variar la tolerancia de 0,002 a 0,010 Da. Es una sensibilidad posterior; no se eligió un parámetro favorable ni se sustituyó el resultado fijado.</p>
<h2>2. La limitación de datos que encontramos</h2>
<p>Enveda tiene 40 moléculas cercanas, 18 fórmulas y 26 pares de identidades, observados en 67 condiciones comparables. <strong>Ningún par tiene tres registros distintos por candidata en la misma condición.</strong> Dos registros permiten comprobar reproducción, pero no usar ambos para estimar fiabilidad y luego declarar una prueba independiente sobre esos mismos registros.</p>
<p>RIKEN sí ofrece 174 moléculas, 71 fórmulas y 107 pares de identidades en 364 condiciones. Reservamos un tercer registro para evaluar y usamos los otros dos como referencias. Hicimos las tres rotaciones; nunca se usó la consulta para seleccionar picos o calcular su peso. Faltan identificadores de adquisición: son registros distintos por contenido, no réplicas experimentales independientes certificadas.</p>
<h2>3. El filtro estable no gana al rival relevante</h2>
<p>El criterio de estabilidad exige que el intervalo de intensidad de una candidata no se solape con el de la otra en las dos referencias, con diferencia de al menos 1% de intensidad total. La regla, sus umbrales y comparadores quedaron fijados antes de medir.</p>{rtable}
<p>Frente a la misma distancia L1 usando todas las intensidades, el filtro pierde <strong>3,54 puntos porcentuales</strong>, IC95 de −6,16 a −0,83. El efecto es negativo en las tres rotaciones. Supera al control aleatorio, pero eso no basta: descartar el resto del espectro pierde información útil para esta regla.</p>
<p>En Enveda, la versión diferencial con una referencia tampoco demuestra mejora: 68,4% frente a 69,0% con L1 completo; solo 18 fórmulas. El coseno lineal alcanza 71,6% en este diagnóstico. No elegimos nuevos pesos con estos resultados. Sus porcentajes tampoco son una mejora frente a R24, porque cambian el promedio por pares, la selección por hash y la representación.</p>
<h2>4. Qué muestran los errores de la base fuerte</h2>
<p>En R10 hay 384 consultas, pero en 133 la respuesta no está entre los 25 candidatos. Para este análisis conservamos las listas originales: 84 consultas tienen la respuesta y al menos un rival cercano de igual fórmula. Son 208 comparaciones; 151 de ellas, de 67 consultas, tienen a la vez puntajes neural, ICEBERG y GLACIER.</p>{btable}
<p>En ese subconjunto común, la base completa gana aproximadamente el 76,9% de las comparaciones y el scorer neural el 56,6%. <strong>Son comparaciones condicionadas a que la respuesta ya esté recuperada.</strong> R10 es GNPS externo sin energía eV utilizable; no permite concluir que el scorer se comporte igual en Enveda.</p>
<p>Los archivos guardados contienen puntajes agregados, no las predicciones espectrales completas. Podemos medir qué componente ordena mejor esos pares, pero todavía <strong>no atribuirle qué picos utiliza</strong>. No se entrenó una fusión ni se alteró el submission.</p>
<h2>Decisión y siguiente investigación</h2>
<ul><li>Conservar el espectro completo y los comparadores simples como referencia. El filtro estable ensayado queda sin promover.</li>
<li>Investigar incertidumbre y peso de las diferencias, manteniendo la información compartida, en un panel adecuado y separado antes de evaluar otra regla.</li>
<li>Resolver primero qué validación sería válida sobre la base fuerte. Claude puede revisar procedencia, exposición de modelos y viabilidad de ese panel en paralelo.</li></ul>
<p>No hace falta una corrida grande de GPU para esta decisión. R21/R22 permanecen en pausa, no hay nuevos submissions y las reservas selladas no se abrieron.</p>
<details><summary>Verificación y archivos reproducibles</summary><p>2.389 separaciones referencia/consulta verificadas; 35.636 métricas; 1.050 márgenes reconstruidos de forma independiente; 80 comprobaciones con consultas alteradas e intercambio de candidatas; 2.288 métricas por componente de R10; 44 resúmenes e intervalos reproducidos. Es auditoría por código separado del mismo asistente, no revisión externa.</p>
<p>PROTOCOL.txt, prepared_manifest.json y results/evaluation_freeze.json conservan la definición previa. results/evaluation.json, audit.json, r10_component_diagnostic.json y presence_sensitivity.json contienen resultados y límites. Reportes y códigos de R24 se mantienen intactos.</p></details>'''
    css='body{font:17px/1.65 system-ui;background:#f7f6f2;color:#20323b;margin:0}main{max-width:1080px;margin:auto;padding:32px 24px 60px}h1{font-size:36px;line-height:1.2}h2{font-size:24px;margin-top:38px}.tag{color:#087b85;font-weight:650}.lead{font-size:21px}.note{background:#e4eeee;border-left:5px solid #087b85;padding:18px 22px;border-radius:6px}img{width:100%;height:auto;margin-top:20px}.scroll{overflow-x:auto}table{width:100%;border-collapse:collapse;background:white;font-size:15px}th,td{padding:11px 14px;border-bottom:1px solid #dae1e2;text-align:left}th{background:#e5eeee}details{background:white;padding:16px 20px;border-radius:8px;border:1px solid #d5dedd}summary{cursor:pointer;font-weight:650}li{margin:9px 0}@media(max-width:650px){main{padding:20px 14px}h1{font-size:29px}.lead{font-size:18px}}'
    doc='<!doctype html><html lang="es"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>R25 · Reproducir una señal antes de entrenarla</title><style>'+css+'</style></head><body><main>'+text+'</main></body></html>'
    (HERE/'REPORT.html').write_text(doc,encoding='utf-8');print(json.dumps(dict(report=str(HERE/'REPORT.html'),bytes=len(doc.encode())),ensure_ascii=False))
if __name__=='__main__':main()
