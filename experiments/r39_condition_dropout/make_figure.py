"""Summary of audited development results, without mixing with leaderboard scores."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from r39_common import *
assert read(HERE/'COMPLETED_REVIEW.json')['status']=='COMPLETE_AUDITED'
os.environ['MPLCONFIGDIR']=str(HERE/'cache/matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

own=read(HERE/'evaluation/development_results.json');base=read(R38/'RESULTS.json')
names=('R34 inicial','Continuación normal','Entrenamiento con ausencias')
colors=('#52647B','#DB8D3C','#087F83')
rows={names[0]:[base['reports']['pretrained__'+m]['primary'] for m in MODES]}
for name,arm in zip(names[1:],ARMS):rows[name]=[own['reports'][arm+'__'+m]['primary'] for m in MODES]
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False})
fig,axes=plt.subplots(2,1,figsize=(12,8.2),sharex=True)
fig.patch.set_facecolor('#F6F8FA')
x=np.arange(4);width=.235
for ax,metric,title,factor in zip(axes,('mrr25','top1'),('Calidad del orden de candidatas · MRR@25','Acierto en la primera propuesta · %'),(1,100)):
    ax.set_facecolor('#F6F8FA');maximum=0
    for j,name in enumerate(names):
        values=np.array([r[metric]*factor for r in rows[name]]);maximum=max(maximum,float(values.max()))
        bars=ax.bar(x+(j-1)*width,values,width,color=colors[j],label=name,zorder=3)
        ax.bar_label(bars,labels=[f'{v:.3f}' if metric=='mrr25' else f'{v:.1f}' for v in values],padding=3,fontsize=10)
    ax.set_ylim(0,maximum*1.22);ax.set_title(title,loc='left',fontweight='bold',pad=13)
    ax.grid(axis='y',color='#DDE2E7',zorder=0);ax.set_axisbelow(True)
axes[-1].set_xticks(x,['Datos\noriginales','Sin energía\nde colisión','Sin tipo\nde instrumento','Sin energía\nni instrumento'])
fig.suptitle('R39 · ¿La red reconoce moléculas cuando faltan metadatos?',x=.065,ha='left',fontsize=17,fontweight='bold',y=.975)
fig.text(.065,.925,'4.096 moléculas de desarrollo ya observado · mismos espectros y candidatas',fontsize=11,color='#425466')
handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.5,.055),ncol=3,frameon=False)
fig.text(.065,.025,'No son puntajes Kaggle ni una confirmación nueva. Top1 distribuye los empates entre candidatas.',fontsize=10,color='#425466')
fig.subplots_adjust(top=.865,bottom=.165,left=.065,right=.98,hspace=.33)
out=HERE/'R39_resultados.png';fig.savefig(out,dpi=170,facecolor=fig.get_facecolor());fig.savefig(HERE/'R39_resultados.svg',facecolor=fig.get_facecolor());plt.close(fig)
save(HERE/'checks/figure_sources.json',dict(utc=utc(),sources={str(p.relative_to(ROOT)):sha(p) for p in (HERE/'evaluation/development_results.json',R38/'RESULTS.json')},
    figure_sha256=sha(out),script_sha256=sha(__file__),metric_top1_has_tie_expectation=True,not_leaderboard=True))
log('FIGURE_WRITTEN',path=str(out))
