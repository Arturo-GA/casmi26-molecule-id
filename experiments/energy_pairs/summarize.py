import json
from pathlib import Path
r=Path(__file__).parent/'results'
audit=json.loads((r/'audit.json').read_text())
metrics=json.loads((r/'metrics.json').read_text())
comp=json.loads((r/'comparisons.json').read_text())
lines=['E3 - efecto de conservar la direccion de energia','CPU; sin Kaggle; etiquetas de motivos, no identificacion molecular.',
       'Pares comparables por molecula: '+str(audit['pairs']),str(audit['panels']),str(audit['sources']),'']
for panel in ['evaluation','np_eval']:
    lines.append(panel)
    for arm,v in metrics.items():
        if panel in v:lines.append(f"  {arm}: n={v[panel]['n']}, BCE={v[panel]['bce']:.5f}, AP={v[panel]['macro_ap']}")
    for name,v in comp.get(panel,{}).items():lines.append(f"  {name}: mejora BCE={v['bce_improvement']:.5f}; IC95={v['ci95']}")
lines+=['','Menor BCE y mayor AP son mejores. Intervalo que cruza cero no demuestra ventaja.',
        'Sin localizacion de enlaces, sin espectros simulados, sin MRR de Kaggle.',
        'Es un piloto ridge; resultado nulo no descarta modelos de energia mas ricos.']
text='\n'.join(lines)+'\n'
(r.parent/'RESULTS.txt').write_text(text,encoding='utf-8');print(text)
