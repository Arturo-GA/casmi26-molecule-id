"""Self-contained R26 report from audited evidence."""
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
def pct(x):return f'{100*x:.1f}%'.replace('.',',')
def interval(s):return pct(s['mean'])+' ['+pct(s['ci95'][0])+'; '+pct(s['ci95'][1])+']'
def table(head,rows):
    return '<div class="scroll"><table><tr>'+''.join('<th>'+html.escape(str(x))+'</th>' for x in head)+'</tr>'+''.join('<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in row)+'</tr>' for row in rows)+'</table></div>'
def main():
    result=read(OUT/'evaluation.json');audit=read(OUT/'audit.json');post=read(OUT/'exploratory_presence.json')
    assert audit['status']=='PASS_SEPARATION_AND_INDEPENDENT_ARITHMETIC'
    metrics={m['method']:m for m in result['metrics'] if m['variant']=='real'}
    labels={'l1_all':'Todas las intensidades\n(L1)','sqrt_cosine':'Coseno con raíz\nde intensidad','soft_noise_l1':'Ponderación por\nincertidumbre','mass_only':'Solo presencia\nde masas','shuffled_weights_l1':'Pesos de incertidumbre\nmezclados al azar'}
    methods=list(labels);values=np.array([metrics[m]['score']['mean']*100 for m in methods]);high=np.array([metrics[m]['score']['ci95'][1]*100 for m in methods]);low=np.array([metrics[m]['score']['ci95'][0]*100 for m in methods])
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'figure.facecolor':'#faf9f5','axes.facecolor':'#faf9f5'})
    fig,axs=plt.subplots(1,2,figsize=(14,6.7),gridspec_kw={'width_ratios':[1.6,1]})
    colors=['#177f8c','#549ba7','#d27a3f','#688767','#b4bfc3']
    axs[0].bar(np.arange(5),values,color=colors,width=.65);axs[0].errorbar(np.arange(5),values,yerr=[values-low,high-values],fmt='none',ecolor='#273841',capsize=4)
    for i,v in enumerate(values):axs[0].text(i,high[i]+1.2,pct(v/100),ha='center',fontsize=10)
    axs[0].set_xticks(np.arange(5),[labels[m] for m in methods],rotation=15,ha='right',fontsize=9);axs[0].set_ylim(0,105);axs[0].set_ylabel('Decisiones correctas entre dos candidatas (%)')
    axs[0].set_title('Con referencias reales conocidas\nLa ponderación suave no demuestra mejora',loc='left',fontweight='bold')
    contrasts=[c for c in result['contrasts'] if c['primary']];names=['L1 completo','L1 de raíces','Peso por intensidad','Coseno con raíz'];dy=np.arange(4)
    delta=np.array([c['delta']['mean']*100 for c in contrasts]);lo=np.array([c['delta']['ci9875'][0]*100 for c in contrasts]);hi=np.array([c['delta']['ci9875'][1]*100 for c in contrasts])
    axs[1].errorbar(delta,dy,xerr=[delta-lo,hi-delta],fmt='o',color='#d27a3f',ecolor='#b66a36',capsize=4)
    axs[1].axvline(0,color='#65767d',linestyle=':',linewidth=1);axs[1].set_yticks(dy,names);axs[1].invert_yaxis();axs[1].set_xlim(-9,8);axs[1].set_xlabel('Diferencia en puntos porcentuales\nIncertidumbre menos comparador')
    axs[1].set_title('Los cuatro controles fijados antes\nIntervalos 98,75% incluyen cero',loc='left',fontweight='bold')
    fig.suptitle('R26 · conservar todos los picos y estimar su variación',x=.025,ha='left',fontweight='bold',fontsize=18)
    fig.text(.025,.055,'RIKEN: 101 moléculas, 42 fórmulas; 233 registros de consulta no puntuados en R24/R25. Barras: IC95 por fórmula.',fontsize=10)
    fig.text(.025,.02,'No es precisión del modelo Kaggle. La ventaja del control de presencia es exploratoria; no se adoptó una nueva base.',fontsize=10,color='#52676d')
    fig.tight_layout(rect=[0,.12,1,.93],w_pad=2);fig.savefig(HERE/'r26_resultados.png',dpi=180);fig.savefig(HERE/'r26_resultados.svg');plt.close(fig)
    image='data:image/png;base64,'+base64.b64encode((HERE/'r26_resultados.png').read_bytes()).decode()
    mt=table(['Comparador','Decisiones correctas · IC95'],[[labels[m].replace('\n',' '),interval(metrics[m]['score'])] for m in methods])
    ct=table(['Incertidumbre frente a…','Diferencia · IC95 (puntos)','Corregidas / dañadas'],[[name,f"{100*c['delta']['mean']:+.2f} [{100*c['delta']['ci95'][0]:+.2f}; {100*c['delta']['ci95'][1]:+.2f}]",f"{c['corrected']} / {c['damaged']}"] for name,c in zip(names,contrasts)])
    text=f'''<p class="tag">CASMI 2026 · R26 · 2 noviembre 2026</p><h1>La incertidumbre de intensidad todavía no aporta una mejora</h1>
<p class="lead">Conservar todos los picos y reducir el peso de los más variables era una alternativa al filtro de R25. En este piloto, la regla suave tampoco supera a los comparadores fijados. El resultado nos evita escalar una hipótesis sin soporte a una corrida de GPU.</p>
<div class="note"><strong>Qué significa el porcentaje:</strong> elegir entre dos candidatas conocidas usando referencias espectrales realmente medidas. La estructura verdadera ya existe entre esas dos. No es identificación abierta de moléculas, precisión de nuestro modelo ni resultado de Kaggle.</div>
<img src="{image}" alt="La ponderación por incertidumbre obtiene 85,0%, L1 completo 87,0% y el control exploratorio de presencia de masas 91,1%; los cuatro contrastes principales no demuestran mejora.">
<h2>1. Qué cambió respecto a R25</h2>
<p>R25 eliminaba picos que no parecían suficientemente estables. R26 conserva todos los picos: los pesos están entre 0,25 y 4, por lo que ninguno desaparece. La variación estimada combina una curva aprendida de otras moléculas (75%) y la variación entre las dos referencias de cada candidata (25%). Esa mezcla, los límites y los comparadores se fijaron antes de medir.</p>
<p>No se entrenó una red. Ajustamos 17 curvas estadísticas de variación de intensidad, con datos de 918 fórmulas ajenas a la evaluación. Otras 214 fórmulas comprobaron la curva sin elegir hiperparámetros. La curva no es una probabilidad de acertar ni una confianza calibrada de identificación.</p>
<h2>2. Qué tiene de nuevo la evaluación y qué no</h2>
<p>RIKEN aporta <strong>101 moléculas, 42 fórmulas, 61 pares de identidades y 125 condiciones</strong>. Elegimos 233 registros de consulta distintos por contenido que R24/R25 no habían puntuado; las comparaciones dirigidas suman 250 porque una consulta puede competir contra más de un rival.</p>
<p>Las consultas quedaron excluidas globalmente de las referencias y de la calibración por fila y hash de contenido. Las fórmulas de evaluación están separadas de las de ajuste y diagnóstico del ruido. Pero las <strong>identidades moleculares ya eran conocidas</strong>, y sin identificadores de adquisición no podemos certificar réplicas experimentales independientes.</p>
<p>Enveda no ofrecía pares comparables con consultas nuevas bajo estas reglas. No cambiamos energías o instrumentos para aparentar más repeticiones. Los resultados de RIKEN no confirman transferencia a Enveda/timsTOF. Tampoco se deben comparar directamente los porcentajes con R25: cambia el panel.</p>
<h2>3. Resultado de la hipótesis principal</h2>{mt}{ct}
<p>La regla suave obtuvo <strong>84,95%</strong>, frente a <strong>86,95%</strong> con L1 completo: diferencia de −2,00 puntos, IC95 [−6,29; +2,71]. La incertidumbre incluye tanto daño como una pequeña mejora; no demuestra un beneficio. Frente al coseno con raíz, la diferencia fue −2,36 puntos. Ninguno de los cuatro contrastes supera el criterio previo, y varias diferencias cambian de signo entre las mitades del panel.</p>
<p>La decisión es <strong>NOT_ESTABLISHED</strong>. No cambia la base y no justifica entrenar una red o hacer un submission con esta ponderación.</p>
<h2>4. Una observación exploratoria: presencia de masas</h2>
<p>El control binario pregunta si aparecen masas de fragmentos compatibles con cada referencia, sin usar su intensidad. Alcanzó <strong>91,10%</strong>. Se incluyó antes de medir; las comparaciones estadísticas específicas de su ventaja se calcularon después y se mantienen como exploratorias.</p>
<p>Respecto al coseno con raíz, corrigió 7 decisiones y dañó 2; delta +3,80 puntos, IC95 [+0,23; +8,63]. Son decisiones repetidas por condición, no 9 moléculas independientes. El intervalo no incorpora la selección posterior de esta observación entre varios resultados.</p>
<p>Al permutar únicamente las intensidades conservando las masas, este control da exactamente el mismo resultado, como debe ocurrir. El coseno con raíz aún obtiene 88,59%: esa permutación conserva información de masa y <strong>no es un control de espectro aleatorio que deba dar 50%</strong>.</p>
<p>La siguiente pregunta no es si entrenamos este porcentaje: es si la presencia de fragmentos puede reproducirse cuando la candidata tiene un espectro <em>predicho</em>, y si aporta algo que la base fuerte no utilice ya. La respuesta actual requiere referencias medidas y una lista de dos candidatas conocidas.</p>
<h2>5. Auditoría, recursos y siguiente paso</h2>
<p>Verificamos las 233 consultas nuevas por contenido, las 125 condiciones y los 3.000 grupos de calibración. Se reconstruyeron las 17 curvas, 303 bins de variación, los 4.500 márgenes de predicción y 26 resúmenes e intervalos. La auditoría usa implementación separada del mismo asistente; no es una revisión externa.</p>
<p>El cálculo principal tardó 4,89 segundos y la auditoría 10,09 segundos; la preparación, programación y revisión llevan más tiempo. Solo CPU a un hilo. Sin GPU, notebooks, submissions, reservas R21/R22 abiertas, NIST o cambios de base.</p>
<p>Conservar el resultado negativo de incertidumbre. El control de presencia merece una hipótesis nueva, congelada y comprobada sobre otros registros y después sobre la base completa. El análisis complementario solicitado a Claude debe definir qué panel y qué exposición de modelos permiten evaluar esa transferencia.</p>
<details><summary>Archivos reproducibles</summary><p>PROTOCOL.txt; survey.py; prepare.py; noise.py; check_contracts.py; run.py; audit.py. Los resultados, parámetros fijados y hashes están en prepared_manifest.json, results/run_freeze.json, results/evaluation.json, results/audit.json y completion_manifest.json.</p></details>'''
    css='body{font:17px/1.65 system-ui;background:#f7f6f2;color:#20323b;margin:0}main{max-width:1100px;margin:auto;padding:32px 24px 60px}h1{font-size:36px;line-height:1.2}h2{font-size:24px;margin-top:38px}.tag{color:#087b85;font-weight:650}.lead{font-size:21px}.note{background:#e4eeee;border-left:5px solid #087b85;padding:18px 22px;border-radius:6px}img{width:100%;height:auto;margin-top:20px}.scroll{overflow-x:auto}table{width:100%;border-collapse:collapse;background:white;font-size:15px;margin:20px 0}th,td{padding:11px 14px;border-bottom:1px solid #dae1e2;text-align:left}th{background:#e5eeee}details{background:white;padding:16px 20px;border-radius:8px;border:1px solid #d5dedd}summary{cursor:pointer;font-weight:650}@media(max-width:650px){main{padding:20px 14px}h1{font-size:29px}.lead{font-size:18px}}'
    doc='<!doctype html><html lang="es"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>R26 · Incertidumbre suave entre isómeros</title><style>'+css+'</style></head><body><main>'+text+'</main></body></html>'
    (HERE/'REPORT.html').write_text(doc,encoding='utf-8');print(json.dumps(dict(report=str(HERE/'REPORT.html'),bytes=len(doc.encode()))))
if __name__=='__main__':main()
