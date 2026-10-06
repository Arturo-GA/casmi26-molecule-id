"""Render compact measured results only; no leaderboard extrapolation."""
import json
from pathlib import Path

root=Path(__file__).parent
r=json.loads((root/'results/metrics.json').read_text())
s=json.loads((root/'results/status.json').read_text())
lines=['E2 - comparacion de isomeros con modelos E1 congelados',
       'CPU; sin entrenamiento nuevo ni ejecuciones Kaggle.',
       'Formula verdadera conocida. Catalogo restringido a estructuras de train.',
       'Metricas locales; NO son estimaciones del leaderboard de CASMI.',
       f"Evaluacion con catalogo previamente construido: {s['elapsed_seconds']:.1f} segundos; no incluye preparacion quimica.",'']
for mode in r:
    lines.append(mode)
    for panel in ['evaluation','np_eval']:
        x=r[mode][panel]
        lines.append(f"  {panel}: {x['ambiguous_queries']} consultas ambiguas / {x['total_queries']}; "
                     f"mediana {x['median_candidates']} candidatos, maximo {x['max_candidates']}")
        for arm,m in x['metrics'].items():
            if m['mrr25'] is not None:
                lines.append(f"    {arm}: MRR25={m['mrr25']:.4f}, top1={m['top1']:.4f}, top25={m['top25']:.4f}")
        for name,v in x['comparisons'].items():
            if v:
                lines.append(f"    {name}: delta MRR25={v['delta_mrr25']:.4f}, "
                             f"IC95 agrupado por formula={v['ci95_formula_cluster_bootstrap']}")
    lines.append('')
lines += ['Limites: una semilla, formulas conocidas, misma distribucion de espectros de E1,',
          'particiones por identidad sin disjuncion de esqueleto. No mide generacion.',
          'Los oraculos usan etiquetas verdaderas: diagnostican ambiguedad de representacion,',
          'no describen un modelo desplegable. No usar resultados para poda dura sin medir retencion.']
text='\n'.join(lines)+'\n'
(root/'RESULTS.txt').write_text(text,encoding='utf-8')
print(text)
